"""
needle_test.py  --  End-to-end accuracy: Needle-in-a-Haystack during real generation.

A secret passcode is hidden at some depth of a long text; the model must answer it.
Prefill (reading the prompt) is exact for all methods; the methods differ only in DECODE
attention (generating the answer), which is where CERTA is meant to run.

Methods compared, same prompt and same prefill KV cache:
  exact        : normal attention
  certa        : certified skipping (BFP16 bit-plane bound, tight2 certificate), error <= eps
  quest@match  : Quest-style top-k blocks (per-block K min/max), SAME kept fraction as CERTA
  quest@25/10  : Quest-style top-k keeping only 25% / 10% of blocks (no guarantee)

Reported per method: accuracy (% passcodes retrieved), kept blocks %, KV memory read % of dense.

Run (CPU ok, ~1 min per prompt per length on your PC):
    python3 needle_test.py --model Qwen/Qwen2.5-0.5B-Instruct --lengths 4096 8192 --depths 0.1 0.3 0.5 0.7 0.9 --trials 2
Needs certified_attention.py and quick_test.py in the same folder.
"""
import argparse, copy, json, math, random, time
import torch
import torch.nn.functional as F
import certified_attention as ca
import quick_test as qt

M = {"name": "exact", "eps": 0.01, "rho": 0.25, "bound": "plane8", "cert": "tight2", "B": 8}
LOG = {"kept": 0.0, "valid": 0.0, "read": 0.0, "dense": 0.0}


def quest_head(q, k, v, scale, rho, B):
    """Quest-style: per-block K min/max bound, keep sink + local + top-rho blocks. No guarantee."""
    Lk, D = k.shape
    nb = (Lk + B - 1) // B
    pad = nb * B - Lk
    kp = F.pad(k, (0, 0, 0, pad)); vp = F.pad(v, (0, 0, 0, pad))
    dev = k.device
    real = (torch.arange(nb * B, device=dev) < Lk)
    kb = kp.view(nb, B, D); rb = real.view(nb, B, 1)
    kmax = torch.where(rb, kb, torch.full_like(kb, -1e30)).amax(1)
    kmin = torch.where(rb, kb, torch.full_like(kb, 1e30)).amin(1)
    U = (q.clamp(min=0) @ kmax.T + q.clamp(max=0) @ kmin.T)[0]          # (nb,)
    U[0] = float("inf"); U[nb - 1] = float("inf")                        # sink + local
    kkeep = max(2, math.ceil(rho * nb))
    keep_b = torch.zeros(nb, dtype=torch.bool, device=dev)
    keep_b[U.topk(min(kkeep, nb)).indices] = True
    keep = keep_b.repeat_interleave(B) & real
    S = (q @ kp.T)[0] * scale
    S = S.masked_fill(~keep, float("-inf"))
    out = torch.softmax(S, -1) @ vp
    nk = keep.sum().item()
    LOG["kept"] += keep_b.sum().item(); LOG["valid"] += nb
    LOG["read"] += 2 * D * 16 * nb + 32 * D * nk; LOG["dense"] += 32 * D * Lk
    return out[None]


def method_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                scale=None, enable_gqa=False, **kw):
    Lq = query.shape[2]
    if M["name"] == "exact" or Lq > 1:          # prefill and exact decode: normal attention
        return ca._orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                             is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    _, H, _, D = query.shape
    Hkv, Lk = key.shape[1], key.shape[2]
    scale = scale if scale is not None else 1 / math.sqrt(D)
    out = torch.empty_like(query, dtype=torch.float32)
    for h in range(H):
        hk = h // (H // Hkv)
        q, k, v = query[0, h].float(), key[0, hk].float(), value[0, hk].float()
        if M["name"] == "certa":
            ca.CFG.update(bound=M["bound"], cert=M["cert"], order="bucket", debug=True)
            o, st = ca.certified_head(q, k, v, scale, M["eps"], M["B"], q_offset=Lk - 1)
            d = ca.CFG["dbg"]
            vb = d["n_b"] > 0
            LOG["kept"] += (d["keep_b"] & vb).sum().item(); LOG["valid"] += vb.sum().item()
            rd, dn = qt.traffic_bits(M["bound"], M["cert"], D, M["B"], d["n_b"].sum().item(),
                                     (d["n_b"] * d["keep_b"]).sum().item(), vb.sum().item(),
                                     (d["n_b"] * (d["keep_lo"] if d["keep_lo"] is not None else d["keep_b"])).sum().item())
            LOG["read"] += rd; LOG["dense"] += dn
        else:
            o = quest_head(q, k, v, scale, M["rho"], M["B"])
        out[0, h] = o
    return out.to(query.dtype)


def build_prompt(tok, hay_ids, L, depth, code):
    needle = f" The secret passcode is {code}. Remember it. "
    question = "\n\nWhat is the secret passcode mentioned in the text above? Answer with the number only."
    budget = L - len(tok(needle + question).input_ids) - 40
    hay = tok.decode(hay_ids[:budget])
    cut = int(len(hay) * depth)
    cut = hay.rfind(". ", 0, cut) + 2 if hay.rfind(". ", 0, cut) > 0 else cut
    text = hay[:cut] + needle + hay[cut:] + question
    msgs = [{"role": "user", "content": text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    return ids


@torch.no_grad()
def decode(model, cache, last_logits, n_new, tok):
    out = []
    nxt = last_logits.argmax(-1, keepdim=True)
    for _ in range(n_new):
        out.append(nxt.item())
        if nxt.item() == tok.eos_token_id:
            break
        r = model(nxt, past_key_values=cache, use_cache=True)
        cache = r.past_key_values
        nxt = r.logits[:, -1].argmax(-1, keepdim=True)
    return tok.decode(out, skip_special_tokens=True)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--bound", default="plane8")
    ap.add_argument("--cert", default="tight2")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--new_tokens", type=int, default=10)
    a = ap.parse_args()
    M.update(eps=a.eps, bound=a.bound, cert=a.cert, B=a.block)
    ca.CFG.update(mass="perkey", vbits=8)          # final CERTA configuration

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"])
    all_hay = tok(text).input_ids
    F.scaled_dot_product_attention = method_sdpa

    rng = random.Random(0)
    methods = ["exact", "certa", "quest@match", "quest@25", "quest@10"]
    res = {m: {"hit": 0, "n": 0, "kept": 0.0, "valid": 0.0, "read": 0.0, "dense": 0.0} for m in methods}
    rows = []
    for L in a.lengths:
        for depth in a.depths:
            for t in range(a.trials):
                code = str(rng.randint(1000000, 9999999))
                off = rng.randint(0, len(all_hay) - L - 10)
                ids = build_prompt(tok, all_hay[off:off + L], L, depth, code)
                t0 = time.time()
                M["name"] = "exact"
                with torch.no_grad():
                    pre = model(ids[:, :-1], use_cache=True)          # exact prefill (all but last token)
                base_cache = pre.past_key_values
                line = {"L": ids.shape[1], "depth": depth, "code": code}
                certa_frac = None
                for m in methods:
                    cache = copy.deepcopy(base_cache)
                    for k_ in LOG: LOG[k_] = 0.0
                    if m == "exact": M["name"] = "exact"
                    elif m == "certa": M["name"] = "certa"
                    else:
                        M["name"] = "quest"
                        M["rho"] = {"quest@match": certa_frac, "quest@25": 0.25, "quest@10": 0.10}[m]
                    with torch.no_grad():
                        r = model(ids[:, -1:], past_key_values=cache, use_cache=True)  # first decode step
                    ans = decode(model, r.past_key_values, r.logits[:, -1], a.new_tokens, tok)
                    hit = code in ans.replace(",", "").replace(" ", "")
                    if m == "certa":
                        certa_frac = max(LOG["kept"] / max(LOG["valid"], 1), 0.01)
                    res[m]["hit"] += hit; res[m]["n"] += 1
                    for k_ in ("kept", "valid", "read", "dense"):
                        res[m][k_] += LOG[k_]
                    line[m] = {"hit": hit, "ans": ans.strip()[:20]}
                rows.append(line)
                print(f"L={line['L']:5d} depth={depth:.1f} code={code}  " +
                      "  ".join(f"{m}:{'OK ' if line[m]['hit'] else 'X  '}" for m in methods) +
                      f"  ({time.time() - t0:.0f}s)")

    print("\n=== SUMMARY (decode-phase attention) ===")
    print(f"{'method':12s} {'accuracy':>9s} {'kept blocks':>12s} {'KV read vs dense':>17s}")
    for m in methods:
        r = res[m]
        acc = 100 * r["hit"] / max(r["n"], 1)
        kept = "100.0%" if m == "exact" else f"{100 * r['kept'] / max(r['valid'], 1):.1f}%"
        read = "100.0%" if m == "exact" else f"{100 * r['read'] / max(r['dense'], 1):.1f}%"
        print(f"{m:12s} {acc:8.1f}% {kept:>12s} {read:>17s}")
    json.dump({"args": vars(a), "summary": res, "rows": rows},
              open(f"needle_{a.model.replace('/', '_')}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
