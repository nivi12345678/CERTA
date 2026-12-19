"""
multi_model.py  --  Run the CERTA evaluation on several open LLMs and print one comparison table.

For each model:
  * reads its head layout (query heads, KV heads -> GQA group size)
  * records Q/K/V for the last --nq queries of a long WikiText segment (decode situation)
  * CERTA (plane8 bound, per-key mass, tight2 certificate) at eps 1% / 5%, V16 / V8,
    each-head order vs shared group order; checks violations + bound validity
  * Quest-style top-k (25% / 10%) on the same rows: KV read and error tail
  * one summary row per model, saved to multi_model_results.json

Default models are all open (no access request needed) and fit on a CPU machine:
    python3 multi_model.py
    python3 multi_model.py --models Qwen/Qwen2.5-0.5B HuggingFaceTB/SmolLM2-360M --ctx 4096
Needs certified_attention.py and quick_test.py in the same folder.
"""
import argparse, gc, json, time
import torch
import torch.nn.functional as F
import certified_attention as ca
import quick_test as qt

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "HuggingFaceTB/SmolLM2-360M",
    "HuggingFaceTB/SmolLM2-1.7B",
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
]


def head_layout(cfg):
    H = cfg.num_attention_heads
    Hkv = getattr(cfg, "num_key_value_heads", None) or H
    return H, Hkv


def fix_kv_heads(Hkv):
    """Some attention paths repeat K/V to all query heads before SDPA. Undo that so the
    memory model sees the real (shared) KV heads."""
    for i, (l, q, k, v, s) in enumerate(qt.REC):
        if k.shape[0] != Hkv and k.shape[0] % Hkv == 0:
            g = k.shape[0] // Hkv
            qt.REC[i] = (l, q, k[::g].contiguous(), v[::g].contiguous(), s)


def run_model(name, a, ids_text):
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    H, Hkv = head_layout(cfg)
    maxpos = getattr(cfg, "max_position_embeddings", a.ctx) or a.ctx
    ctx = min(a.ctx, maxpos)
    print(f"\n######## {name}: {cfg.num_hidden_layers} layers, {H} query heads, {Hkv} KV heads "
          f"(group {H // Hkv}), context used {ctx}")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    ids = tok(ids_text, return_tensors="pt").input_ids[:, a.offset:a.offset + ctx]
    qt.REC.clear(); qt.NQ["n"] = a.nq
    t0 = time.time()
    F.scaled_dot_product_attention = qt.recording_sdpa
    with torch.no_grad():
        model(ids)
    F.scaled_dot_product_attention = ca._orig_sdpa
    del model; gc.collect()
    fix_kv_heads(Hkv)
    print(f"  recorded {len(qt.REC)} layers in {time.time() - t0:.0f}s")

    res = {"model": name, "layers": cfg.num_hidden_layers, "q_heads": H, "kv_heads": Hkv,
           "group": H // Hkv, "ctx": ctx, "certa": [], "quest": []}
    for eps in a.eps:
        for vb in a.vbits:
            for order in a.orders:
                r = qt.evaluate("plane8", a.block, order, eps, "tight2", "perkey", vb)
                res["certa"].append({k: r[k] for k in ("eps", "vbits", "order", "skip_pct", "kv_traffic_pct",
                                                       "kv_traffic_gqa_pct", "violations", "bound_valid", "worst_err")})
                print(f"  CERTA eps={eps:<5} V{vb:<2d} {order:6s} skip={r['skip_pct']:6.2f}%  "
                      f"KV read GQA={r['kv_traffic_gqa_pct']:5.1f}%  worst err={100 * r['worst_err']:.3f}%  "
                      f"viol={r['violations']}  bound_ok={r['bound_valid']}")
    for rho in a.quest:
        qr = qt.evaluate_quest(rho, a.block)
        res["quest"].append(qr)
        print(f"  Quest {int(rho * 100):>3d}%        KV read GQA={qr['kv_traffic_gqa_pct']:5.1f}%  "
              f"max err={100 * qr['max_err']:.1f}%  rows>1%={qr['gt1']:.1f}%  rows>5%={qr['gt5']:.2f}%")
    qt.REC.clear(); gc.collect()
    return res


def main():
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--offset", type=int, default=0, help="token offset of the text segment")
    ap.add_argument("--nq", type=int, default=32)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--vbits", type=int, nargs="+", default=[8])
    ap.add_argument("--orders", nargs="+", default=["bucket", "group"])
    ap.add_argument("--quest", type=float, nargs="*", default=[0.25, 0.10])
    a = ap.parse_args()

    text = "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"][:20000])
    all_res = []
    for name in a.models:
        try:
            all_res.append(run_model(name, a, text))
        except Exception as e:                      # gated / too big / unsupported -> skip, keep going
            print(f"  !! skipped {name}: {type(e).__name__}: {str(e)[:200]}")
        json.dump(all_res, open("multi_model_results.json", "w"), indent=2)

    print("\n================ SUMMARY (KV memory read with GQA sharing; dense = 100%) ================")
    print(f"{'model':38s} {'grp':>3s} {'ctx':>5s} | {'CERTA e=1%':>10s} {'CERTA e=5%':>10s} | "
          f"{'Quest25':>7s} {'maxerr':>6s} | {'Quest10':>7s} {'maxerr':>6s} | {'viol':>4s}")
    for r in all_res:
        def best(eps):
            c = [x for x in r["certa"] if x["eps"] == eps]
            return min(x["kv_traffic_gqa_pct"] for x in c) if c else float("nan")
        q = {round(x["rho"], 2): x for x in r["quest"]}
        viol = sum(x["violations"] for x in r["certa"])
        q25, q10 = q.get(0.25), q.get(0.1)
        print(f"{r['model'][:38]:38s} {r['group']:3d} {r['ctx']:5d} | {best(0.01):9.1f}% {best(0.05):9.1f}% | "
              f"{(q25 or {}).get('kv_traffic_gqa_pct', float('nan')):6.1f}% {100 * (q25 or {}).get('max_err', float('nan')):5.1f}% | "
              f"{(q10 or {}).get('kv_traffic_gqa_pct', float('nan')):6.1f}% {100 * (q10 or {}).get('max_err', float('nan')):5.1f}% | {viol:4d}")
    print("(CERTA error is guaranteed <= eps; Quest 'maxerr' is the worst attention-output error seen)")


if __name__ == "__main__":
    main()
