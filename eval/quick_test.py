"""
quick_test.py  --  ONE model run, then compare every certified-skipping option offline.

Step A: run the model once on a long text and record Q, K, V of every layer/head
        for the last --nq queries (= decode situation: new tokens, long history).
Step B: for every (bound, block size, order, eps) run the certificate on the recorded
        data and report % blocks skipped + violations (must be 0).

Run (CPU is fine):
    python3 quick_test.py --model Qwen/Qwen2.5-0.5B --ctx 4096
    python3 quick_test.py --model Qwen/Qwen2.5-1.5B --ctx 8192
Needs certified_attention.py in the same folder.
"""
import argparse, math, json, time, itertools
import torch
import torch.nn.functional as F
import certified_attention as ca

REC = []          # list of (layer, q[H,nq,D], k[Hkv,L,D], v[Hkv,L,D], scale)
NQ = {"n": 64}

def recording_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                   scale=None, enable_gqa=False, **kw):
    D = query.shape[-1]
    REC.append((len(REC),
                query[0, :, -NQ["n"]:].detach().float().cpu(),
                key[0].detach().float().cpu(), value[0].detach().float().cpu(),
                scale if scale is not None else 1 / math.sqrt(D)))
    return ca._orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                         is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)

def traffic_bits(bound, cert, D, B, n_valid_keys, n_kept_keys, n_valid_blocks):
    """KV bits read for one query-head decode step (hardware memory model).
    K stored as BFP16 (16-bit mantissa + 8-bit exponent per channel per block), V as 16-bit.
    Dense baseline reads 16-bit K + 16-bit V for every valid key."""
    if bound.startswith("plane"):
        N = int(bound.replace("plane", ""))
        sketch, k_rest, meta_blk = N * D, (16 - N) * D, 8 * D      # bit-plane read for ALL keys; 8-bit exponent per channel per block
    elif bound.startswith("lowbit"):
        N = int(bound.replace("lowbit", ""))
        sketch, k_rest, meta_blk = N * D, 16 * D, 8                # separate low-bit copy of K
    elif bound == "minmax":
        sketch, k_rest, meta_blk = 0, 16 * D, 2 * D * 16           # Quest-style per-block K min/max
    else:                                                          # oracle: free perfect bound (ideal)
        sketch, k_rest, meta_blk = 0, 16 * D, 0
    meta_blk += {"basic": 0, "tight2": 2 * 16, "tight": 2 * D * 8}[cert]
    read = sketch * n_valid_keys + (k_rest + 16 * D) * n_kept_keys + meta_blk * n_valid_blocks
    dense = 32 * D * n_valid_keys
    return read, dense

def group_traffic(bound, cert, vbits, D, B, n_b, keep_u, keep_lo_u, nchan=None):
    """KV bits read for ONE decode row of ONE KV head (shared by its GQA query heads).
    n_b: (nb,) valid keys per block; keep_u: union of kept blocks over the group;
    keep_lo_u: union of blocks refined in progressive mode (or None)."""
    nvk = n_b.sum().item(); nvb = (n_b > 0).sum().item()
    kept_keys = (n_b * keep_u).sum().item()
    if bound.startswith("chan"):
        U = int(nchan)                                      # channels glanced (union over the GQA group)
        sketch = 8 * U * nvk
        k_rest = 8 * U + 16 * (D - U)                       # kept keys: rest of the mantissas
        meta = 8 * D + 2 * D * 8                            # exponents + 8-bit min/max summary
    elif bound == "tier":
        ref_keys = (n_b * keep_lo_u).sum().item()          # keys whose 8-bit plane was read
        sketch = 8 * D * ref_keys
        k_rest = 8 * D                                      # kept keys: the other 8 bits
        meta = 8 * D + 2 * D * 8                            # exponents + 8-bit min/max per block
    elif bound.startswith("prog"):
        N = int(bound.replace("prog", ""))
        ref_keys = (n_b * keep_lo_u).sum().item()
        sketch = N * D * nvk + N * D * ref_keys
        k_rest = (16 - 2 * N) * D
        meta = 8 * D
    elif bound.startswith("plane"):
        N = int(bound.replace("plane", ""))
        sketch, k_rest, meta = N * D * nvk, (16 - N) * D, 8 * D
    elif bound.startswith("lowbit"):
        N = int(bound.replace("lowbit", ""))
        sketch, k_rest, meta = N * D * nvk, 16 * D, 8
    elif bound == "minmax":
        sketch, k_rest, meta = 0, 16 * D, 2 * D * 16
    else:                                                   # oracle (ideal, free bound)
        sketch, k_rest, meta = 0, 16 * D, 0
    meta += {"basic": 0, "tight2": 2 * 16, "tight": 2 * D * 8}[cert]
    if vbits == 8:
        meta += 8 * D                                       # V scale per column per block
    read = sketch + (k_rest + vbits * D) * kept_keys + meta * nvb
    return read, 32 * D * nvk


def traffic_bits(bound, cert, D, B, n_valid_keys, n_kept_keys, n_valid_blocks, n_ref_keys=None):
    """(used by needle_test / longbench_test) per-head accounting.
    Builds per-block arrays so per-block metadata is counted once PER BLOCK."""
    nvb = max(int(n_valid_blocks), 1)
    n_b = torch.full((nvb,), n_valid_keys / nvb)
    keep = torch.full((nvb,), n_kept_keys / max(n_valid_keys, 1))
    lo = torch.full((nvb,), (n_ref_keys if n_ref_keys is not None else n_kept_keys) / max(n_valid_keys, 1))
    nchan = int(bound.replace("chan", "")) if bound.startswith("chan") else None
    b = bound if not bound.startswith("prog") else "plane8"
    return group_traffic(b, cert, ca.CFG.get("vbits", 16), D, B, n_b, keep, lo, nchan)


def evaluate(bound, B, order, eps, cert="basic", mass="block", vbits=16):
    ca.CFG.update(bound=bound, order=order, cert=cert, mass=mass, vbits=vbits, debug=True)
    kept = valid = viol = 0
    worst = 0.0
    ok = True
    per_layer = []
    rd_h = dn_h = rd_g = dn_g = 0.0
    for layer, q, k, v, scale in REC:
        H, nq, D = q.shape
        Hkv, L = k.shape[0], k.shape[1]
        G = H // Hkv
        lk = lv = 0
        for hk in range(Hkv):
            keeps, lows, chs = [], [], []
            ca.CFG["prio_ext"] = None
            if order == "group":
                # Shared order for the GQA group: rank blocks by the HIGHEST bound over the group's
                # query heads (one ordering unit per KV head). Guarantee holds for any order.
                ca.CFG.update(order="bucket")
                Us = []
                for h in range(hk * G, (hk + 1) * G):
                    ca.certified_head(q[h], k[hk], v[hk], scale, eps, B, q_offset=L - nq)
                    Us.append(ca.CFG["dbg"]["U"])
                Ug = torch.stack(Us).amax(0)
                nbk = Ug.shape[1]
                bidx = torch.arange(nbk, dtype=torch.float32)[None, :]
                ca.CFG["prio_ext"] = torch.floor(Ug * 1.4426950408889634) + bidx / (nbk + 1)
            for h in range(hk * G, (hk + 1) * G):
                _, st = ca.certified_head(q[h], k[hk], v[hk], scale, eps, B, q_offset=L - nq)
                d = ca.CFG["dbg"]
                vb = d["n_b"] > 0
                kb = (d["keep_b"] & vb).sum().item(); tb = vb.sum().item()
                kept += kb; valid += tb; lk += kb; lv += tb
                viol += st["violations"]; worst = max(worst, st["max_err"]); ok &= st["bound_ok"]
                keeps.append(d["keep_b"] & vb)
                lows.append(d["keep_lo"] & vb if d["keep_lo"] is not None else d["keep_b"] & vb)
                chs.append(d["chmask"] if d.get("chmask") is not None else torch.ones(nq, D, dtype=torch.bool))
                for r in range(nq):                     # per-head accounting (no sharing)
                    a_, b_ = group_traffic(bound, cert, vbits, D, B, d["n_b"][r].float(),
                                           keeps[-1][r].float(), lows[-1][r].float(), chs[-1][r].sum().item())
                    rd_h += a_; dn_h += b_
            ku = torch.stack(keeps).any(0); lu = torch.stack(lows).any(0); cu = torch.stack(chs).any(0)
            for r in range(nq):                         # GQA-shared accounting (hardware)
                a_, b_ = group_traffic(bound, cert, vbits, D, B, d["n_b"][r].float(),
                                       ku[r].float(), lu[r].float(), cu[r].sum().item())
                rd_g += a_; dn_g += b_
        per_layer.append(round(100 * (1 - lk / lv), 1))
    ca.CFG.update(debug=False, prio_ext=None)
    return dict(bound=bound, block=B, order=order, eps=eps, cert=cert, mass=mass, vbits=vbits,
                skip_pct=round(100 * (1 - kept / valid), 2), violations=viol,
                kv_traffic_pct=round(100 * rd_h / dn_h, 1), kv_traffic_gqa_pct=round(100 * rd_g / dn_g, 1),
                worst_err=worst, bound_valid=ok, per_layer_skip=per_layer)


def evaluate_quest(rho, B):
    """Quest-style top-k (no guarantee) on the same recorded rows: error distribution + KV read
    (per-head and GQA-shared: a block is read once per KV head if any query head in the group picks it)."""
    errs = []
    rd_h = dn_h = rd_g = dn_g = 0.0
    for layer, q, k, v, scale in REC:
        H, nq, D = q.shape
        Hkv, L = k.shape[0], k.shape[1]
        G = H // Hkv
        nb = (L + B - 1) // B; pad = nb * B - L
        qpos = torch.arange(nq) + (L - nq)
        kpos = torch.arange(nb * B)
        valid = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] < L)
        nvb = valid.view(nq, nb, B).any(-1)
        n_b = valid.view(nq, nb, B).sum(-1).float()
        for hk in range(Hkv):
            kh, vh = F.pad(k[hk], (0, 0, 0, pad)), F.pad(v[hk], (0, 0, 0, pad))
            kb = kh.view(nb, B, D); real = (kpos < L).view(nb, B, 1)
            kmax = torch.where(real, kb, torch.full_like(kb, -1e30)).amax(1)
            kmin = torch.where(real, kb, torch.full_like(kb, 1e30)).amin(1)
            keeps = []
            for h in range(hk * G, (hk + 1) * G):
                qh = q[h]
                U = qh.clamp(min=0) @ kmax.T + qh.clamp(max=0) @ kmin.T
                U = U.masked_fill(~nvb, float("-inf"))
                U[:, 0] = float("inf")
                U[torch.arange(nq), (qpos // B).clamp(max=nb - 1)] = float("inf")
                kk = max(2, math.ceil(rho * nb))
                keep_b = torch.zeros(nq, nb, dtype=torch.bool)
                keep_b.scatter_(1, U.topk(min(kk, nb), dim=1).indices, True)
                keep_b &= nvb
                keeps.append(keep_b)
                keep = keep_b.repeat_interleave(B, dim=1) & valid
                S = (qh @ kh.T) * scale
                ex = torch.softmax(S.masked_fill(~valid, float("-inf")), -1) @ vh
                ap_ = torch.softmax(S.masked_fill(~keep, float("-inf")), -1) @ vh
                errs.append(((ap_ - ex).abs().amax(-1) / vh.abs().max()))
                rd_h += (2 * D * 16 * nvb.sum() + 32 * D * (n_b * keep_b).sum()).item()
                dn_h += 32 * D * n_b.sum().item()
            ku = torch.stack(keeps).any(0)
            rd_g += (2 * D * 16 * nvb.sum() + 32 * D * (n_b * ku).sum()).item()
            dn_g += 32 * D * n_b.sum().item()
    e = torch.cat(errs)
    return dict(rho=rho, kv_traffic_pct=round(100 * rd_h / dn_h, 1), kv_traffic_gqa_pct=round(100 * rd_g / dn_g, 1),
                max_err=e.max().item(), p999=torch.quantile(e, 0.999).item(),
                gt1=100 * (e > 0.01).float().mean().item(), gt5=100 * (e > 0.05).float().mean().item(),
                gt10=100 * (e > 0.10).float().mean().item())


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--nq", type=int, default=64)
    ap.add_argument("--bounds", nargs="+", default=["plane8"])
    ap.add_argument("--blocks", type=int, nargs="+", default=[8])
    ap.add_argument("--orders", nargs="+", default=["bucket"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--certs", nargs="+", default=["tight2"])
    ap.add_argument("--mass", nargs="+", default=["perkey"])
    ap.add_argument("--vbits", type=int, nargs="+", default=[8])
    ap.add_argument("--quest", type=float, nargs="*", default=[0.25, 0.10, 0.05],
                    help="Quest-style top-k budgets to compare (fraction of blocks kept)")
    a = ap.parse_args()
    _src = open(ca.__file__).read()
    if any(b.startswith("chan") for b in a.bounds) and "CHANNEL-SELECTIVE" not in _src:
        raise SystemExit("certified_attention.py is an OLD version (no chanR bound). Replace it with the newest "
                         "download (check: grep -c CHANNEL-SELECTIVE certified_attention.py must print 1).")
    NQ["n"] = a.nq

    # ---- Step A: one recording run
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :a.ctx]
    F.scaled_dot_product_attention = recording_sdpa
    with torch.no_grad():
        model(ids)
    F.scaled_dot_product_attention = ca._orig_sdpa
    print(f"recorded {len(REC)} layers in {time.time()-t0:.0f}s")

    # ---- Step B: offline sweep
    rows = []
    combos = list(itertools.product(a.bounds, a.blocks, a.orders, a.eps, a.certs, a.mass, a.vbits))
    for bound, B, order, eps, cert, mass, vb in combos:
        t1 = time.time()
        r = evaluate(bound, B, order, eps, cert, mass, vb)
        rows.append(r)
        print(f"{bound:7s} {order:6s} {cert:6s} mass={mass:6s} V{vb:<2d} eps={eps:<5} skip={r['skip_pct']:6.2f}%  "
              f"KVread per-head={r['kv_traffic_pct']:5.1f}%  GQA-shared={r['kv_traffic_gqa_pct']:5.1f}%  "
              f"viol={r['violations']}  bound_ok={r['bound_valid']}  ({time.time()-t1:.0f}s)")

    if a.quest:
        print("\n=== QUEST-STYLE TOP-K (no guarantee) on the same rows ===")
        print(f"{'budget':>7s} {'KVread':>7s} {'KVread GQA':>11s} {'max err':>8s} {'99.9%ile':>9s} {'rows>1%':>8s} {'rows>5%':>8s} {'rows>10%':>9s}")
        for rho in a.quest:
            qr = evaluate_quest(rho, a.blocks[0])
            print(f"{rho:7.2f} {qr['kv_traffic_pct']:6.1f}% {qr['kv_traffic_gqa_pct']:10.1f}% {100*qr['max_err']:7.2f}% "
                  f"{100*qr['p999']:8.2f}% {qr['gt1']:7.2f}% {qr['gt5']:7.2f}% {qr['gt10']:8.2f}%")
        print("(CERTA: every output error <= eps by construction; 'viol' must be 0)")

    rows.sort(key=lambda r: r["kv_traffic_gqa_pct"])
    print("\n=== RANKING (lowest GQA-shared KV read first; dense = 100%) ===")
    print(f"{'bound':7s} {'order':6s} {'mass':6s} {'V':>3s} {'eps':>6s} {'skip%':>7s} {'KV/head%':>9s} {'KV GQA%':>8s} {'viol':>5s}")
    for r in rows:
        print(f"{r['bound']:7s} {r['order']:6s} {r['mass']:6s} {r['vbits']:3d} {r['eps']:6} {r['skip_pct']:7.2f} "
              f"{r['kv_traffic_pct']:9.1f} {r['kv_traffic_gqa_pct']:8.1f} {r['violations']:5d}")
    out = f"quick_{a.model.replace('/', '_')}_{a.ctx}.json"
    json.dump(rows, open(out, "w"), indent=2)
    print(f"saved {out}")

if __name__ == "__main__":
    main()
