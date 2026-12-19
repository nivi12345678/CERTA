"""
attn_compare.py -- which attention arithmetic is more accurate, with and without CERTA?

Uses the REAL attention heads you already dumped for the chip test
(qwen_L4_H0.npz, qwen_L12_H3.npz, qwen_L20_H7.npz: q, K, V, scale).

Methods compared (all on the SAME head, same scores):
  exact          float softmax(q.K) @ V                      (the reference)
  sgddf_soft     the SG-DDF unit, bit-exact (softmax_hw.py, module 'soft', mode 3)
  sgddf_stable   the SG-DDF unit, mode 1 (Stable, no pruning)
  sgddf_renorm   SG-DDF + exact renormalisation (ablation: removes the 'sum != 1' droop)
  hfa            H-FA log-domain unit  -- PLACEHOLDER, filled in once the H-FA paper is uploaded
Each is run twice: on ALL keys, and on only the keys CERTA keeps (CERTA in front).

Error metric = the SAME one CERTA guarantees:
  err = max_d |o_d - o_exact_d| / max|V|      (in %)
Also printed: sum of the probabilities (should be 1.00) and % of keys the unit itself pruned.

Run (from the folder that has certified_attention.py and quick_test.py):
  python3 attn_compare.py --npz certa_hw/qwen_L4_H0.npz certa_hw/qwen_L12_H3.npz certa_hw/qwen_L20_H7.npz
"""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from softmax_hw import HWSoftmax          # the bit-exact SG-DDF unit

try:
    import certified_attention as ca     # CERTA (must be next to this file or on the path)
except ImportError:
    ca = None


def exact_probs(s):
    return torch.softmax(s, dim=-1)


def unit_probs(name):
    if name == "exact":
        return exact_probs, None
    if name.startswith("deep2"):
        # softmax_pipe_deep2.v: LUT exp with index d[10:3]  == module 'shift3';
        # its MODE-3 gate is 768 (=3.0 in Q8.8), not 3072 as in softmax_hw.py
        import softmax_hw as sh
        mode = {"deep2_m1": 1, "deep2_m3": 3}[name]
        u = HWSoftmax("shift3", mode)
        old = sh.GATE_Q
        def f(s, u=u, old=old):
            sh.GATE_Q = 768
            try: return u(s, dim=-1)
            finally: sh.GATE_Q = old
        return f, u
    if name == "sgddf_soft":
        u = HWSoftmax("soft", 3)
    elif name == "sgddf_stable":
        u = HWSoftmax("soft", 1)
    elif name == "sgddf_renorm":
        u = HWSoftmax("soft", 3, renorm=True)
    elif name == "hfa":
        return None, None                 # filled in later
    else:
        raise ValueError(name)
    return (lambda s: u(s, dim=-1)), u


def certa_keep(q, K, V, scale, eps, B=8):
    """Boolean mask (L,) of the keys CERTA keeps for this decode step."""
    ca.CFG.update(bound="plane8", cert="tight2", mass="perkey", vbits=8, order="bucket", debug=True)
    ca.certified_head(q[None], K, V, scale, eps, B, q_offset=K.shape[0] - 1)
    d = ca.CFG["dbg"]
    keep = d["keep_b"].repeat_interleave(B, dim=1)[0, :K.shape[0]] & d["valid"][0, :K.shape[0]]
    return keep


def run_head(path, eps, methods):
    z = np.load(path)
    q = torch.tensor(z["q"], dtype=torch.float32)
    K = torch.tensor(z["K"], dtype=torch.float32)
    V = torch.tensor(z["V"], dtype=torch.float32)
    scale = float(z["scale"])
    s = (K @ q) * scale                                  # (L,) real attention scores
    vmax = V.abs().max()
    o_ref = exact_probs(s) @ V

    keepsets = {"all keys": torch.ones_like(s, dtype=torch.bool)}
    if ca is not None:
        keepsets[f"CERTA eps={eps:g}"] = certa_keep(q, K, V, scale, eps)

    rows = []
    for kname, keep in keepsets.items():
        s_k = s.masked_fill(~keep, -1e9)                  # skipped keys look 'masked' to the unit
        for m in methods:
            fn, unit = unit_probs(m)
            if fn is None:
                rows.append((kname, m, None, None, None, keep.float().mean().item()))
                continue
            p = fn(s_k[None])[0].float()
            o = p @ V
            err = ((o - o_ref).abs().max() / vmax).item() * 100
            psum = p.sum().item()
            pruned = unit.stats()["cut_n_pct"] if unit is not None else 0.0
            rows.append((kname, m, err, psum, pruned, keep.float().mean().item()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--methods", nargs="+",
                    default=["exact", "deep2_m1", "deep2_m3", "sgddf_soft", "sgddf_renorm", "hfa"])
    a = ap.parse_args()
    if ca is None:
        print("NOTE: certified_attention.py not found next to this script -> CERTA rows skipped.\n")
    for path in a.npz:
        print(f"\n=== {os.path.basename(path)} ===")
        print(f"{'keys used':>16} | {'method':>13} | {'error %':>8} | {'prob sum':>8} | {'unit pruned %':>13} | {'keys kept %':>11}")
        print("-" * 86)
        for kname, m, err, psum, pruned, kept in run_head(path, a.eps, a.methods):
            if err is None:
                print(f"{kname:>16} | {m:>13} | {'(todo)':>8} | {'':>8} | {'':>13} | {kept*100:10.1f}%")
            else:
                print(f"{kname:>16} | {m:>13} | {err:8.3f} | {psum:8.3f} | {pruned:13.1f} | {kept*100:10.1f}%")
    print("\nerror % = worst output error vs exact attention, as % of max|V| (same metric CERTA guarantees).")
    print("prob sum should be 1.000; below 1 means the unit loses part of the attention weight.")


if __name__ == "__main__":
    main()
