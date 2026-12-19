"""
hfa_emul.py -- software emulation of H-FA (Alexandridis & Dimitrakopoulos, arXiv:2511.00295,
"H-FA: A Hybrid Floating-Point and Logarithmic Approach to Hardware Accelerated FlashAttention").

Reconstructed from the paper text (their RTL is not public), Sections IV-V:
  * scores s = q.k and the running max m stay in floating point
  * (m_old - m_new)*log2(e) and (s - m_new)*log2(e) are clamped to [-15, 0] and quantised to
    fixed point with 7 fractional bits                                   (Sec. V)
  * V is BF16; log2|v| ~= (E - bias) + M  (Mitchell, exact 7-bit mantissa)  (Eq. 18)
  * the output O = [l, o] is accumulated key by key in the log domain:        (Eq. 14)
        log2|O_i| = max(A,B) + log2(1 +/- 2^-|A-B|)
        A = log2|O_{i-1}| + quant((m_{i-1}-m_i) log2 e),  B = log2|V_i| + quant((s_i-m_i) log2 e)
    with log2(1 +/- x) ~= +/- x  (Mitchell, Eq. 17), and 2^-|A-B| = 2^-p * 2^-f,
    2^-f from an 8-segment piecewise-linear table                              (Eq. 19)
  * normalisation is a subtraction  log2|o| - log2|l|                         (Eq. 15)
  * back to linear: 2^I (1 + F)                                               (Eqs. 20-22)
All log-domain words keep 7 fractional bits (truncation).
"""
import math
import torch

FRAC = 7
LOG2E = 1.0 / math.log(2.0)
NEG = -1.0e4                    # "log of zero" sentinel


def _q(x):
    """fixed point, 7 fractional bits, truncation (floor)"""
    return torch.floor(x * (1 << FRAC)) / (1 << FRAC)


def _pow2_neg(d):
    """2^-d for d >= 0: integer part = right shift, fraction = 8-segment PWL (Eq. 19)."""
    d = torch.clamp(d, min=0.0, max=60.0)
    p = torch.floor(d)
    f = d - p
    seg = torch.floor(f * 8)
    t = f * 8 - seg
    y0 = torch.pow(2.0, -seg / 8)
    y1 = torch.pow(2.0, -(seg + 1) / 8)
    frac = _q(y0 + (y1 - y0) * t)
    return _q(frac * torch.pow(2.0, -p))


def _lns_add(LA, SA, LB, SB):
    """log-domain signed add: returns (log2|a+b|, sign) with Mitchell log2(1 +/- x) ~= +/- x"""
    big = torch.maximum(LA, LB)
    x = _pow2_neg((LA - LB).abs())
    same = SA == SB
    L = big + torch.where(same, x, -x)
    S = torch.where(LA > LB, SA, SB)
    empty_a, empty_b = LA <= NEG / 2, LB <= NEG / 2
    L = torch.where(empty_a, LB, torch.where(empty_b, LA, _q(L)))
    S = torch.where(empty_a, SB, torch.where(empty_b, SA, S))
    return L, S


def _to_lns(v):
    """BF16 value -> (log2|v| via Mitchell, sign).  log2|v| ~= e + m  where |v| = 2^e (1+m)"""
    v = v.to(torch.bfloat16).float()
    mant, ex = torch.frexp(v.abs())               # |v| = mant * 2^ex, mant in [0.5,1)
    m = 2 * mant - 1                              # 1+m in [1,2)
    L = (ex - 1).float() + m
    L = torch.where(v == 0, torch.full_like(L, NEG), _q(L))
    S = torch.where(v < 0, -torch.ones_like(v), torch.ones_like(v))
    return L, S


def _from_lns(L, S):
    I = torch.floor(L)
    F = L - I
    out = torch.pow(2.0, I) * (1 + F)
    return torch.where(L <= NEG / 2, torch.zeros_like(out), S * out)


def hfa_attention(scores, V):
    """scores: (..., Lq, Lk) float, masked entries = -inf.   V: (..., Lk, D).
    Returns (..., Lq, D) computed with the H-FA log-domain datapath, key by key."""
    *bs, Lq, Lk = scores.shape
    D = V.shape[-1]
    dev = scores.device
    s = scores.float()
    Vf = torch.cat([torch.ones(*V.shape[:-1], 1, device=dev), V.float()], dim=-1)   # [1, v]
    LV, SV = _to_lns(Vf)                                                            # (..., Lk, D+1)
    LO = torch.full((*bs, Lq, D + 1), NEG, device=dev)
    SO = torch.ones((*bs, Lq, D + 1), device=dev)
    m = torch.full((*bs, Lq, 1), -float("inf"), device=dev)
    for j in range(Lk):
        sj = s[..., j:j + 1]                                   # (..., Lq, 1)
        ok = torch.isfinite(sj)
        if not bool(ok.any()):
            continue
        m_new = torch.where(ok, torch.maximum(m, sj), m)
        resc = torch.where(torch.isfinite(m), _q(torch.clamp((m - m_new) * LOG2E, -15, 0)),
                           torch.zeros_like(m))
        off = _q(torch.clamp((sj - m_new) * LOG2E, -15, 0))
        A = torch.where(LO <= NEG / 2, LO, LO + resc)
        B = LV[..., j:j + 1, :].expand_as(LO) + off
        B = torch.where(ok & (LV[..., j:j + 1, :].expand_as(LO) > NEG / 2), B,
                        torch.full_like(B, NEG))
        LO, SO = _lns_add(A, SO, B, SV[..., j:j + 1, :].expand_as(SO))
        m = m_new
    Lo, So = LO[..., 1:], SO[..., 1:]
    Ll = LO[..., :1]
    return _from_lns(_q(Lo - Ll), So)


if __name__ == "__main__":
    torch.manual_seed(0)
    for L in (8, 64, 512):
        q = torch.randn(4, 64); K = torch.randn(L, 64); V = torch.randn(L, 64)
        sc = (q @ K.T) / 8
        ref = torch.softmax(sc, -1) @ V
        out = hfa_attention(sc, V)
        print(f"L={L:4d}  H-FA max err / max|V| = {((out-ref).abs().max()/V.abs().max()).item()*100:.3f}%")
