"""
e2e_compare.py -- END-TO-END comparison inside a real LLM (perplexity, lower = better).

Every attention layer of the model is replaced (for the generated / decode rows) by one of:
  exact          normal softmax attention                      (reference)
  sgddf          the SG-DDF unit, bit-exact (softmax_pipe_deep2 maths: LUT idx>>3, mode 3, gate 3)
  sgddf_wide     the SG-DDF unit in mode 1 (no extra pruning) + ONE wide division at the end
                 = the version we plan to connect after CERTA
  hfa            H-FA log-domain FlashAttention (hfa_emul.py, reconstructed from the paper)
  certa          CERTA chooses the blocks, exact softmax on them
  certa+sgddf_wide   CERTA chooses the blocks, the SG-DDF unit (wide divider) computes them
  certa+hfa      CERTA chooses the blocks, H-FA computes them

Fair setup (same as the other CERTA tests): the prompt is processed normally, and the method
is used for the last T positions of every chunk (the "decode" rows); perplexity is measured on
exactly those T positions for every method.

Run (from the eval/ folder):
  python3 e2e_compare.py --model Qwen/Qwen2.5-0.5B --ctx 2048 --chunks 8 --T 32
  (add --device cpu if the GPU gives trouble; --methods to pick a subset)
"""
import argparse, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softmax_hw import HWSoftmax
from hfa_emul import hfa_attention
import certified_attention as ca
import softmax_hw
softmax_hw.GATE_Q = 768      # SG-DDF gate = 3.0 (Q8.8 768), as in softmax_pipe_deep2.v and the paper

_orig_sdpa = F.scaled_dot_product_attention
STATE = {"method": "exact", "T": 32, "eps": 0.05, "kept": 0.0, "valid": 0.0}
UNITS = {}


def certa_mask(q, k, v, scale, eps):
    """q: (H, T, D)  k,v: (H, L, D)  -> keep mask (H, T, L) from CERTA (plane8/tight2/perkey/V8)."""
    H, T, D = q.shape
    L = k.shape[1]
    ca.CFG.update(bound="plane8", cert="tight2", mass="perkey", vbits=8, order="bucket", debug=True)
    masks = []
    for h in range(H):
        ca.certified_head(q[h].float(), k[h].float(), v[h].float(), scale, eps, 8, q_offset=L - T)
        d = ca.CFG["dbg"]
        kb = d["keep_b"].repeat_interleave(8, dim=1)[:, :L] & d["valid"][:, :L]
        masks.append(kb)
        STATE["kept"] += (d["keep_b"] & (d["n_b"] > 0)).sum().item()
        STATE["valid"] += (d["n_b"] > 0).sum().item()
    return torch.stack(masks)


def certa_hw_mask(q, k, v, scale, eps):
    """Keep mask from the CHIP's exact integer algorithm (bit-exact with the RTL), per head and row."""
    import certa_hw_fast as HWF
    H, T, D = q.shape
    L = k.shape[1]
    qn, kn, vn = q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy()
    mask = torch.zeros(H, T, L, dtype=torch.bool)
    for h in range(H):
        for t in range(T):
            Lk = L - T + t + 1
            r = HWF.keep_blocks(qn[h, t], kn[h, :Lk], vn[h, :Lk], scale, eps)
            for b in r["kept"]:
                mask[h, t, b * 8:min((b + 1) * 8, Lk)] = True
            STATE["kept"] += r["n_kept"]; STATE["valid"] += r["nb"]
    return mask


def sgddf_wide_probs(s, keep):
    """The SG-DDF unit's exact exponential (LUT, idx = d>>3, mode 1, Q8.8 scores), but the per-window
    65536/sum divider is replaced by ONE wide division at the end (the planned CERTA hook-up)."""
    u = UNITS.setdefault("_exp", HWSoftmax("shift3", 1, device=s.device))
    qv = torch.round(s.masked_fill(~keep, 0) * 256).to(torch.int64)
    big = torch.tensor(1 << 40, dtype=torch.int64, device=s.device)
    mx = torch.where(keep, qv, -big).amax(-1, keepdim=True)
    ev = torch.where(keep, u._exp(qv - mx), torch.zeros_like(qv)).double()
    return (ev / ev.sum(-1, keepdim=True).clamp(min=1)).float()


def rows_attention(q, k, v, scale, method):
    """q: (H,T,D) k,v: (H,L,D); causal; returns (H,T,D)."""
    H, T, D = q.shape
    L = k.shape[1]
    s = (q.float() @ k.float().transpose(-1, -2)) * scale                  # (H,T,L)
    pos = torch.arange(L, device=q.device)
    qpos = torch.arange(L - T, L, device=q.device)
    causal = pos[None, :] <= qpos[:, None]
    keep = causal[None].expand(H, T, L)
    unit = method
    if method.startswith("certa"):
        fn = certa_hw_mask if method.startswith("certa_hw") else certa_mask
        keep = keep & fn(q, k, v, scale, STATE["eps"]).to(q.device)
        unit = method.split("+")[1] if "+" in method else "exact"
    s = s.masked_fill(~keep, float("-inf"))
    vf = v.float()
    if unit == "exact":
        return torch.softmax(s, -1) @ vf
    if unit == "sgddf":
        u = UNITS.setdefault(unit, HWSoftmax("shift3", 3, device=q.device))
        p = u(s.masked_fill(~keep, -1e9), dim=-1).float()
        return p @ vf
    if unit == "sgddf_wide":
        return sgddf_wide_probs(s, keep) @ vf
    if unit == "hfa":
        return hfa_attention(s, vf)
    raise ValueError(unit)


def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                 scale=None, enable_gqa=False, **kw):
    m = STATE["method"]
    T = STATE["T"]
    if m == "exact" or query.shape[2] <= T:
        return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    out = _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                     is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    B, H, L, D = query.shape
    Hkv = key.shape[1]
    if Hkv != H:
        key = key.repeat_interleave(H // Hkv, dim=1)
        value = value.repeat_interleave(H // Hkv, dim=1)
    sc = scale if scale is not None else 1.0 / math.sqrt(D)
    for b in range(B):
        o = rows_attention(query[b, :, L - T:], key[b], value[b], sc, m)
        out[b, :, L - T:] = o.to(out.dtype)
    return out


def load_text(name):
    from datasets import load_dataset
    if name == "c4":
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        return "\n\n".join(x["text"] for _, x in zip(range(2000), ds))
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--methods", nargs="+",
                    default=["exact", "sgddf", "sgddf_wide", "hfa",
                             "certa", "certa+sgddf_wide", "certa+hfa",
                             "certa_hw", "certa_hw+sgddf_wide", "certa_hw+hfa"])
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    ids = tok(load_text(a.dataset), return_tensors="pt").input_ids[0]
    chunks = [ids[i * a.ctx:(i + 1) * a.ctx] for i in range(a.chunks)]
    F.scaled_dot_product_attention = patched_sdpa
    STATE.update(T=a.T, eps=a.eps)
    print(f"model={a.model} dataset={a.dataset} ctx={a.ctx} chunks={a.chunks} T={a.T} eps={a.eps} device={dev}")
    print(f"{'method':>18} | {'perplexity':>10} | {'vs exact':>9} | {'CERTA blocks kept':>17} | time")
    print("-" * 74)
    base = None
    for m in a.methods:
        STATE.update(method=m, kept=0.0, valid=0.0)
        nll = cnt = 0.0
        t0 = time.time()
        for c in chunks:
            x = c[None].to(dev)
            with torch.no_grad():
                logits = model(x).logits[0, -a.T - 1:-1].float()
            tgt = x[0, -a.T:]
            nll += F.cross_entropy(logits, tgt, reduction="sum").item()
            cnt += a.T
        ppl = math.exp(nll / cnt)
        base = ppl if m == "exact" else base
        rel = f"{ppl - base:+.3f}" if base is not None else ""
        kept = f"{100 * STATE['kept'] / STATE['valid']:.1f}%" if STATE["valid"] else "-"
        print(f"{m:>18} | {ppl:10.3f} | {rel:>9} | {kept:>17} | {time.time() - t0:.0f}s", flush=True)
    F.scaled_dot_product_attention = _orig_sdpa


if __name__ == "__main__":
    main()
