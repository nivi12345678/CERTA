"""
validate.py  --  Independent checks that the skip % / guarantee results are not a glitch.

  CHECK 0  file version      : certified_attention.py has the newest features
  CHECK 1  reference sanity  : our independent float64 reference == PyTorch's own attention
  CHECK 2  plumbing          : with skipping OFF (eps=0) our output == reference (mask, GQA, positions OK)
  CHECK 3  guarantee         : with skipping ON, error vs reference (separate float64 code) <= eps, every row
  CHECK 4  bound             : smallest (bound - true block max) in float64 >= 0
  CHECK 5  counting          : skip % recounted independently from the kept-block mask
  CHECK 6  robustness        : skip % on several different text segments (mean +- spread)

Run:  python3 validate.py --model Qwen/Qwen2.5-0.5B --ctx 8192 --segments 3
Needs certified_attention.py and quick_test.py in the same folder.
"""
import argparse, math, statistics, time
import torch
import torch.nn.functional as F
import certified_attention as ca
import quick_test as qt

PASS = {}

def report(name, ok, detail):
    PASS[name] = PASS.get(name, True) and ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def reference(q, k, v, scale, q_offset):
    """Plain, independent exact attention in float64 (no shared code with the algorithm)."""
    q, k, v = q.double(), k.double(), v.double()
    out = torch.empty(q.shape[0], v.shape[1], dtype=torch.float64)
    for i in range(q.shape[0]):
        t = q_offset + i                         # absolute position of this query
        s = (k[:t + 1] @ q[i]) * scale           # causal: keys 0..t only
        p = torch.exp(s - s.max()); p = p / p.sum()
        out[i] = p @ v[:t + 1]
    return out

def check_segment(seg, eps_list, bound, B, heads_per_layer):
    skips = {e: [0, 0] for e in eps_list}
    worst_ratio = {e: 0.0 for e in eps_list}
    plumb, refsdpa, min_margin = 0.0, 0.0, float("inf")
    for layer, q, k, v, scale in qt.REC:
        H, nq, D = q.shape
        Hkv, L = k.shape[0], k.shape[1]
        off = L - nq
        for h in list(range(H))[:heads_per_layer]:
            hk = h // (H // Hkv)
            ref = reference(q[h], k[hk], v[hk], scale, off)
            vmax = v[hk].abs().max().double()

            # CHECK 1: our reference vs PyTorch's attention with an explicit causal mask
            mask = torch.arange(L)[None, :] <= (torch.arange(nq)[:, None] + off)
            pt = ca._orig_sdpa(q[h][None, None], k[hk][None, None], v[hk][None, None],
                               attn_mask=mask[None, None], scale=scale)[0, 0].double()
            refsdpa = max(refsdpa, ((pt - ref).abs().max() / vmax).item())

            # CHECK 2: skipping OFF
            ca.CFG.update(bound=bound, order="bucket", cert="tight", debug=False)
            o0, _ = ca.certified_head(q[h], k[hk], v[hk], scale, 0.0, B, q_offset=off)
            plumb = max(plumb, ((o0.double() - ref).abs().max() / vmax).item())

            for eps in eps_list:
                ca.CFG.update(debug=True)
                o, st = ca.certified_head(q[h], k[hk], v[hk], scale, eps, B, q_offset=off)
                d = ca.CFG["dbg"]
                # CHECK 3: guarantee vs independent reference
                err = ((o.double() - ref).abs().amax(-1) / vmax)
                worst_ratio[eps] = max(worst_ratio[eps], (err.max() / eps).item())
                # CHECK 5: independent recount (valid blocks only)
                validb = d["n_b"] > 0
                kept = (d["keep_b"] & validb).sum().item()
                skips[eps][0] += kept; skips[eps][1] += validb.sum().item()
                # CHECK 4: bound margin in float64
                S = (q[h].double() @ k[hk].double().T) * scale
                Lk = k.shape[1]; nb = d["nb"]; pad = nb * B - Lk
                S = F.pad(S, (0, pad), value=float("-inf"))
                S = S.masked_fill(~d["valid"], float("-inf")).view(nq, nb, B).amax(-1)
                m = (d["U"].double() - S)[validb]
                min_margin = min(min_margin, m.min().item())
    ca.CFG.update(debug=False)
    return dict(refsdpa=refsdpa, plumb=plumb, worst_ratio=worst_ratio, min_margin=min_margin,
                skip={e: 100 * (1 - a / b) for e, (a, b) in skips.items()})

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--nq", type=int, default=16)
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--bound", default="lowbit8")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--heads", type=int, default=4, help="heads checked per layer (speed)")
    a = ap.parse_args()

    print("CHECK 0  file version")
    src = open(ca.__file__).read()
    report("file_version", all(s in src for s in ("omode", "tight", "lowbit", "debug")),
           "certified_attention.py has order/tight/lowbit/debug features")
    if not PASS["file_version"]:
        print("  -> replace certified_attention.py with the newest version, then re-run."); return

    qt.NQ["n"] = a.nq
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"])
    all_ids = tok(text, return_tensors="pt").input_ids
    per_seg = {e: [] for e in a.eps}
    for s in range(a.segments):
        start = s * (all_ids.shape[1] // a.segments)          # far-apart text segments
        ids = all_ids[:, start:start + a.ctx]
        qt.REC.clear()
        F.scaled_dot_product_attention = qt.recording_sdpa
        with torch.no_grad():
            model(ids)
        F.scaled_dot_product_attention = ca._orig_sdpa
        t0 = time.time()
        r = check_segment(s, a.eps, a.bound, a.block, a.heads)
        print(f"\nSEGMENT {s} (tokens {start}..{start + a.ctx})  [{time.time() - t0:.0f}s]")
        report("1_reference_sanity", r["refsdpa"] < 1e-4,
               f"max |our reference - PyTorch| / max|V| = {r['refsdpa']:.1e}  (should be ~1e-6)")
        report("2_plumbing", r["plumb"] < 1e-4,
               f"skipping OFF: max |ours - reference| / max|V| = {r['plumb']:.1e}  (should be ~1e-6)")
        for e in a.eps:
            report(f"3_guarantee_eps{e}", r["worst_ratio"][e] <= 1.0,
                   f"worst error used {100 * r['worst_ratio'][e]:.1f}% of the allowed eps={e}")
        report("4_bound_valid", r["min_margin"] >= -1e-6,
               f"smallest (bound - true max) = {r['min_margin']:.2e}  (must be >= 0)")
        for e in a.eps:
            per_seg[e].append(r["skip"][e])
            print(f"  [INFO] 5_recount eps={e}: skip = {r['skip'][e]:.2f}%")

    print("\nCHECK 6  robustness across segments")
    for e in a.eps:
        xs = per_seg[e]
        sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        print(f"  eps={e}: skip = {statistics.mean(xs):.1f}% +- {sd:.1f}  (segments: {[round(x, 1) for x in xs]})")
    print("\nOVERALL:", "ALL CHECKS PASSED" if all(PASS.values()) else
          "SOME CHECKS FAILED: " + ", ".join(k for k, v in PASS.items() if not v))

if __name__ == "__main__":
    main()
