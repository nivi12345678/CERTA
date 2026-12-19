"""
e2e_ci.py -- same perplexity test as e2e_compare.py, plus a 95% bootstrap
confidence interval for every perplexity change (paired, over the scored tokens).

Does NOT modify e2e_compare.py; it imports it. Put this file next to e2e_compare.py.

Example:
  python3 e2e_ci.py --model gpt2 --dataset wikitext --ctx 1024 --chunks 8 --T 32 \
      --eps 0.05 --device cpu --methods exact certa certa_hw
Per-token losses are also saved to  ci_<model>_<dataset>.pt  so nothing has to be rerun.
"""
import argparse, math, time, os
import torch
import torch.nn.functional as F
import e2e_compare as E


def bootstrap_delta(nll_m, nll_ref, n_boot=2000, seed=0):
    """Paired bootstrap of ppl(method) - ppl(ref) over the same tokens."""
    g = torch.Generator().manual_seed(seed)
    n = nll_m.numel()
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    d = torch.exp(nll_m[idx].mean(1)) - torch.exp(nll_ref[idx].mean(1))
    lo, hi = torch.quantile(d, torch.tensor([0.025, 0.975], dtype=d.dtype)).tolist()
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--methods", nargs="+", default=["exact", "certa", "certa_hw"])
    a = ap.parse_args()
    assert a.methods[0] == "exact", "put 'exact' first (it is the reference)"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    ids = tok(E.load_text(a.dataset), return_tensors="pt").input_ids[0]
    chunks = [ids[i * a.ctx:(i + 1) * a.ctx] for i in range(a.chunks)]
    F.scaled_dot_product_attention = E.patched_sdpa
    E.STATE.update(T=a.T, eps=a.eps)
    print(f"model={a.model} dataset={a.dataset} ctx={a.ctx} chunks={a.chunks} T={a.T} eps={a.eps} device={dev}")
    print(f"{'method':>12} | {'ppl':>8} | {'vs exact':>8} | {'95% CI of change':>20} | {'kept':>6} | time")
    print("-" * 78)
    per_tok = {}
    for m in a.methods:
        E.STATE.update(method=m, kept=0.0, valid=0.0)
        losses = []
        t0 = time.time()
        for c in chunks:
            x = c[None].to(dev)
            with torch.no_grad():
                logits = model(x).logits[0, -a.T - 1:-1].float()
            losses.append(F.cross_entropy(logits, x[0, -a.T:], reduction="none").double().cpu())
        nll = torch.cat(losses)
        per_tok[m] = nll
        ppl = math.exp(nll.mean().item())
        kept = f"{100 * E.STATE['kept'] / E.STATE['valid']:.1f}%" if E.STATE["valid"] else "-"
        if m == "exact":
            delta, ci = "", ""
        else:
            ref = per_tok["exact"]
            delta = f"{ppl - math.exp(ref.mean().item()):+.3f}"
            lo, hi = bootstrap_delta(nll, ref)
            ci = f"[{lo:+.3f}, {hi:+.3f}]"
        print(f"{m:>12} | {ppl:8.3f} | {delta:>8} | {ci:>20} | {kept:>6} | {time.time() - t0:.0f}s", flush=True)
        torch.save(per_tok, f"ci_{a.model.split('/')[-1]}_{a.dataset}.pt")
    F.scaled_dot_product_attention = E._orig_sdpa


if __name__ == "__main__":
    main()
