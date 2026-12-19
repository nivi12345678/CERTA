"""
certa_golden.py -- BIT-EXACT reference model of the CERTA hardware (bound engine + certifier).

The Verilog in rtl/ must produce exactly the same integers as this file.
Everything here is integer arithmetic (Python ints), mirroring the RTL step by step.

------------------------------------------------------------------------------------
HARDWARE NUMBER FORMATS (one attention head, one decode step)
------------------------------------------------------------------------------------
  D   = 64 channels (head dimension)        B  = 8 keys per block
  q   : int16 per channel, QF=10 fraction bits.  Software folds the attention scale
        and log2(e) into q, so scores come out directly in log2 units.
  K   : BFP16 per (block, channel): 4-bit exponent code c in 0..15 (e = c + E_MIN),
        16-bit signed mantissa m;  k = m * 2^(e-15).
        Stored as two bit-planes: hi = m >> 8 (signed 8 bit, floor), lo = m & 0xFF.
  score (integer)  s = sum_d q_d * m_d << c_d                 (real = s * 2^-31, log2 units)
  bound (integer)  u = sum_d q_d * ((hi_d + [q_d>0]) << 8) << c_d   >= s  (exact, no rounding)
  exp2 with DIRECTED rounding (64-entry LUT, W=24 fraction bits):
        exp2_up(x) >= 2^x * 2^24   (used for skipped-mass BOUNDS  -> never underestimates)
        exp2_dn(x) <= 2^x * 2^24   (used for real kept MASS       -> never overestimates)
  rf  : tight2 V-range factor per block, Q0.8 (0..256), rounded UP by software.
  eps : Q0.16 (eps_fx = floor(eps * 65536)), rounded DOWN by software.

CERTIFICATE (one comparison per processed block):
        stop when   (S << 17)  <=  L * eps_fx        i.e.  2*S/L <= eps
  S = bound on the weight of all NOT-yet-read blocks (x their V-range factor)
  L = real weight of all blocks read so far
------------------------------------------------------------------------------------
"""
import math

D, B = 64, 8
QW, QF = 16, 10
E_MIN = -6                      # exponent code 0 -> e = -6 ; code 15 -> e = 9
LOG2_FRAC = 31                  # integer score unit = 2^-31 (log2 units)
W = 24                          # exp2 output fraction bits
LUT_BITS = 6                    # 64-entry exp2 LUT
NB_MAX, KMAX = 1024, 8192
N_BUCKETS = 64


# ------------------------------------------------------------------ exp2 LUTs (directed rounding)
def _lut():
    up = [math.ceil(2.0 ** ((i + 1) / 64) * 2 ** W) for i in range(64)]
    dn = [math.floor(2.0 ** (i / 64) * 2 ** W) for i in range(64)]
    return up, dn

LUT_UP, LUT_DN = _lut()


def exp2_dir(nd, up):
    """2^(-nd * 2^-31) * 2^24 with directed rounding. nd >= 0 (distance below the reference)."""
    assert nd >= 0
    I = nd >> LOG2_FRAC
    F = nd & ((1 << LOG2_FRAC) - 1)
    fnz = 1 if F else 0
    g = ((1 << LOG2_FRAC) - F) if fnz else 0       # 2^x = 2^-(I+fnz) * 2^(g/2^31)
    idx = g >> (LOG2_FRAC - LUT_BITS)
    sh = I + fnz
    if up:
        if sh >= 26:
            return 1
        return (LUT_UP[idx] + (1 << sh) - 1) >> sh
    if sh >= 26:
        return 0
    return LUT_DN[idx] >> sh


def ceil_shift(x, k):
    """ceil(x / 2^k) for x >= 0 (what the RTL does when the reference moves up)."""
    if k <= 0:
        return x
    if k >= 40:
        return 1 if x else 0
    return (x + (1 << k) - 1) >> k


def ceil_div_pow2_signed(u, k):
    """ceil(u / 2^k) for signed u (arithmetic)."""
    return -((-u) >> k)


# ------------------------------------------------------------------ dot products (shared dot unit)
def dot(q, op, c):
    return sum(q[d] * op[d] << c[d] for d in range(D))


def bound_operand(q, hi):
    return [((hi[d] + (1 if q[d] > 0 else 0)) << 8) for d in range(D)]


def exact_operand(hi, lo):
    return [hi[d] * 256 + lo[d] for d in range(D)]


# ------------------------------------------------------------------ the full hardware algorithm
def run(q, khi, klo, kexp, rf, num_keys, eps_fx, trace=False):
    """q: [D] ints; khi/klo: [num_keys][D]; kexp: [nb][D] codes; rf: [nb]; returns dict."""
    nb = (num_keys + B - 1) // B
    nforce = 1 if nb == 1 else 2
    # ---------------- PHASE A: bound engine, one key per cycle, running reference (integer log2)
    ref = None
    meta = []                                   # per block: (M', refb, ubf)
    Macc = Ub = None
    for k in range(num_keys):
        b, first = k // B, (k % B == 0)
        last = (k % B == B - 1) or (k == num_keys - 1)
        u = dot(q, bound_operand(q, khi[k]), kexp[b])
        kc = ceil_div_pow2_signed(u, LOG2_FRAC)
        ref_new = kc if ref is None else max(ref, kc)
        delta = 0 if ref is None else ref_new - ref
        m = exp2_dir((ref_new << LOG2_FRAC) - u, up=True)
        if first:
            Macc, Ub = m, u
        else:
            Macc, Ub = ceil_shift(Macc, delta) + m, max(Ub, u)
        ref = ref_new
        if last:
            Mp = (Macc * rf[b] + 255) >> 8
            meta.append((Mp, ref, Ub >> LOG2_FRAC))
    ref_final = ref
    # ---------------- PHASE A2: align all block bounds to the final reference, buckets, S
    Mf, bucket = [0] * nb, [0] * nb
    hist = [0] * N_BUCKETS
    S = 0
    forced = lambda b: b == 0 or b == nb - 1
    for b in range(nb - 1, -1, -1):
        Mp, refb, ubf = meta[b]
        Mf[b] = ceil_shift(Mp, ref_final - refb)
        S += Mf[b]
        bucket[b] = min(N_BUCKETS - 1, ref_final - ubf)
        if not forced(b):
            hist[bucket[b]] += 1
    pos = [0] * N_BUCKETS
    for i in range(1, N_BUCKETS):
        pos[i] = pos[i - 1] + hist[i - 1]
    order = [0] * (nb - nforce)
    for b in range(nb - 1, -1, -1):              # counting sort: newest first inside a bucket
        if not forced(b):
            order[pos[bucket[b]]] = b
            pos[bucket[b]] += 1
    emit = [0] + ([nb - 1] if nb > 1 else []) + order
    S_total = S
    # ---------------- PHASE B: read blocks in order, real mass, certificate check
    L, kept, stopped = 0, [], False
    for i, b in enumerate(emit):
        nk = num_keys - B * b if b == nb - 1 else B
        Lb = 0
        for j in range(nk):
            k = B * b + j
            s = dot(q, exact_operand(khi[k], klo[k]), kexp[b])
            Lb += exp2_dir((ref_final << LOG2_FRAC) - s, up=False)
        L += Lb
        S -= Mf[b]
        kept.append(b)
        if i + 1 == nb:                          # every block read -> exact attention (fallback)
            break
        if i + 1 >= nforce and (S << 17) <= L * eps_fx:
            stopped = True                       # proven: error <= eps -> skip the rest
            break
    return dict(nb=nb, ref_final=ref_final, S_total=S_total, S_final=S, L_final=L,
                kept=kept, n_kept=len(kept), exact_fallback=0 if stopped else 1,
                emit=emit, Mf=Mf, bucket=bucket)


# ------------------------------------------------------------------ float formats (software side)
def to_hw(qf, Kf, Vf, scale, eps):
    """Float tensors (numpy) -> hardware integers. q is pre-multiplied by scale*log2(e)."""
    import numpy as np
    Lk = Kf.shape[0]
    nb = (Lk + B - 1) // B
    q = np.clip(np.round(qf * scale * math.log2(math.e) * 2 ** QF), -32768, 32767).astype(np.int64)
    Kp = np.zeros((nb * B, D)); Kp[:Lk] = Kf
    kexp = np.zeros((nb, D), dtype=np.int64)
    m = np.zeros((nb * B, D), dtype=np.int64)
    for b in range(nb):
        blk = Kp[b * B:(b + 1) * B]
        mx = np.abs(blk).max(0)
        e = np.where(mx > 0, np.floor(np.log2(np.maximum(mx, 1e-300))) + 1, E_MIN)
        e = np.clip(e, E_MIN, E_MIN + 15).astype(np.int64)
        kexp[b] = e - E_MIN
        m[b * B:(b + 1) * B] = np.clip(np.round(blk / 2.0 ** (e - 15)), -32768, 32767)
    hi = m >> 8
    lo = m & 0xFF
    # tight2 V-range factor per block (rounded UP), eps rounded DOWN
    vabs = float(np.abs(Vf).max()) or 1.0
    Vmin_g, Vmax_g = float(Vf.min()), float(Vf.max())
    rf = []
    for b in range(nb):
        vb = Vf[b * B:min((b + 1) * B, Lk)]
        Rb = max(float(vb.max()) - Vmin_g, Vmax_g - float(vb.min()), 0.0)
        rf.append(int(min(256, math.ceil(min(Rb, 2 * vabs) / (2 * vabs) * 256))))
    eps_fx = int(math.floor(eps * 65536))
    return dict(q=[int(x) for x in q], khi=[[int(x) for x in r] for r in hi[:Lk]],
                klo=[[int(x) for x in r] for r in lo[:Lk]], kexp=[[int(x) for x in r] for r in kexp],
                rf=rf, num_keys=Lk, eps_fx=eps_fx)


def float_check(hw, res, Vf):
    """Independent float check of the guarantee: attention with the hardware's stored q/K,
    all keys vs kept blocks only. Error relative to max|V| must be <= eps."""
    import numpy as np
    n = hw["num_keys"]
    s = np.array([dot(hw["q"], exact_operand(hw["khi"][k], hw["klo"][k]), hw["kexp"][k // B])
                  for k in range(n)], dtype=np.float64) * 2.0 ** -LOG2_FRAC
    w = np.exp2(s - s.max())
    exact = (w[:, None] * Vf[:n]).sum(0) / w.sum()
    keep = np.zeros(n, bool)
    for b in res["kept"]:
        keep[b * B:min((b + 1) * B, n)] = True
    wk = np.where(keep, w, 0.0)
    approx = (wk[:, None] * Vf[:n]).sum(0) / wk.sum()
    err = float(np.abs(approx - exact).max() / np.abs(Vf[:n]).max())
    return err
