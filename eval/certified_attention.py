"""
certified_attention.py  --  Step 1 experiment for the Certified Sparse Attention Accelerator.

Question: on real LLM attention, how many key BLOCKS can we skip while
GUARANTEEING   max|o_sparse - o_exact| <= eps * max|V|   for every output?

Method (one query row, keys split into blocks of size B):
  1. Bound   : U_b = scale * ( q+ . kmax_b  +  q- . kmin_b )  >= every real score in block b
               (kmin/kmax = per-column min/max of the block's keys, stored once, like Quest)
  2. Order   : always compute the sink block (first) and the local block (own position) first,
               then the rest in descending U_b.
  3. Certify : after computing k blocks exactly (running log-sum-exp L_k),
               the skipped mass is at most  S_k = sum_{remaining b} n_b * exp(U_b).
               Output error <= 2 * (S_k / exp(L_k)) * max|V|.
               Stop at the first k with 2*S_k/exp(L_k) <= eps   ->  certified.
               If never, all blocks are computed  ->  exact fallback.

Outputs: % blocks skipped (= QK^T, K reads, V reads saved), measured worst error
(must never exceed eps -> checks the proof), and perplexity with sparse attention.

Install : pip install torch transformers datasets accelerate
Run     : python certified_attention.py --model Qwen/Qwen2.5-0.5B --ctx 4096
          python certified_attention.py --model meta-llama/Llama-3.2-1B --ctx 8192
Assumes : batch 1, pure causal mask (no padding), HF "sdpa" attention path.
"""
import argparse, math, json
import torch
import torch.nn.functional as F

_orig_sdpa = F.scaled_dot_product_attention


# ------------------------------------------------------------------ hardware number format
def bfp16(kp, B):
    """Block floating point, PER-CHANNEL exponent: for each block of B keys and each of the D
    channels, one shared exponent; every value keeps a 16-bit signed integer mantissa.
    (LLM keys have outlier channels; a single exponent per block would let them set the scale
    for all channels and cost precision.)  value = m * unit[b, d],  unit = 2^(e - 15),
    e = floor(log2(max |k| in that block-channel)) + 1.
    Returns (stored K, integer mantissa as float, unit per element)."""
    n, D = kp.shape
    kb = kp.view(n // B, B, D)
    mx = kb.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)          # (nb, 1, D)
    e = torch.floor(torch.log2(mx)) + 1
    unit = torch.pow(2.0, e - 15)
    m = torch.round(kb / unit).clamp(-32768, 32767)
    unit_el = unit.expand(-1, B, -1).reshape(n, D)
    return (m * unit).view(n, D), m.view(n, D), unit_el


def stored_k(k, B):
    """K exactly as the hardware stores it for the current bound mode (for reference checks)."""
    if not any(CFG.get("bound", "").startswith(p) for p in ("plane", "prog", "chan")):
        return k
    Lk = k.shape[0]; nb = (Lk + B - 1) // B
    kp = F.pad(k, (0, 0, 0, nb * B - Lk))
    return bfp16(kp, B)[0][:Lk]


# ------------------------------------------------------------------ core algorithm
def _plane_ukey(q, m_int, unit, N, scale, valid):
    """Per-key upper bound from the top N mantissa bits (bit-plane) of BFP16 K.
    k_hi = floor(m / 2^(16-N)) * 2^(16-N) * unit  ->  0 <= k - k_hi < step  (truncation is one-sided)
    q.k <= q.k_hi + sum_d max(q_d,0) * step_d    (exact; no Q rounding)"""
    sh = 2.0 ** (16 - N)
    k_hi = torch.floor(m_int / sh) * sh * unit
    step = sh * unit
    u = (q @ k_hi.T + q.clamp(min=0) @ step.T) * scale
    u = u + 1e-6 * u.abs() + 1e-7                                       # float-rounding safety
    return u.masked_fill(~valid, float("-inf"))


def quantize_v8(v, B):
    """V stored as INT8 per (block, column) with a power-of-2 scale. Returns (stored V, max abs error)."""
    Lk, D = v.shape
    nb = (Lk + B - 1) // B
    vp = F.pad(v, (0, 0, 0, nb * B - Lk)).view(nb, B, D)
    mx = vp.abs().amax(1, keepdim=True).clamp_min(1e-30)
    st = torch.pow(2.0, torch.ceil(torch.log2(mx / 127)))                 # power-of-2 step
    vq = (torch.round(vp / st).clamp(-127, 127) * st).view(nb * B, D)[:Lk]
    return vq, (vq - v).abs().max()


def certified_head(q, k, v, scale, eps, B, q_offset=0):
    """q:(Lq,D) k,v:(Lk,D) for ONE head. Returns (out, stats).
    CFG options: bound (plane8 | prog4 | oracle | minmax | lowbit8), cert (basic|tight2|tight),
                 order (bucket|sorted|sequential), mass (block|perkey), vbits (16|8)."""
    Lq, D = q.shape
    Lk = k.shape[0]
    nb = (Lk + B - 1) // B
    pad = nb * B - Lk
    kp = F.pad(k, (0, 0, 0, pad))
    mode = CFG.get("bound", "minmax")
    planed = mode.startswith("plane") or mode.startswith("prog") or mode.startswith("chan") or mode == "tier"
    if planed:
        kp, m_int, unit = bfp16(kp, B)          # hardware K format (attention uses stored K)
    v_orig = v
    v_err = 0.0
    if CFG.get("vbits", 16) == 8:
        v, v_err = quantize_v8(v, B)            # hardware V format (attention uses stored V)
    qpos = torch.arange(Lq, device=q.device) + q_offset
    kpos = torch.arange(nb * B, device=q.device)
    valid = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] < Lk)

    # exact scores (hardware computes only kept blocks; all computed here to measure)
    S = (q @ kp.T) * scale
    S = S.masked_fill(~valid, float("-inf"))
    Sb = S.view(Lq, nb, B)
    lse_b = torch.logsumexp(Sb, dim=-1)
    n_b = valid.view(Lq, nb, B).sum(-1)
    logn = torch.log(n_b.clamp(min=1).float())

    # ---- 1. bounds (U = block max bound, M = log of block MASS bound)
    u_key = None
    chmask = None
    if mode.startswith("plane"):
        u_key = _plane_ukey(q, m_int, unit, int(mode.replace("plane", "")), scale, valid)
    elif mode.startswith("chan"):
        # CHANNEL-SELECTIVE certified bound: top-R channels of |q| use the 8-bit plane of K
        # (tight); all other channels use a per-block 8-bit min/max summary rounded OUTWARD.
        # Every channel term is >= q_d * k_d, so u >= s still holds exactly.
        R = int(mode.replace("chan", ""))
        top = q.abs().topk(min(R, D), dim=-1).indices
        chmask = torch.zeros(Lq, D, dtype=torch.bool, device=q.device).scatter(1, top, True)
        sel = q * chmask
        rest = q * (~chmask)
        sh = 256.0
        k_hi = torch.floor(m_int / sh) * sh * unit
        step = sh * unit
        u_sel = sel @ k_hi.T + sel.clamp(min=0) @ step.T                    # (Lq, nb*B)
        mb = m_int.view(nb, B, D)
        realk = (kpos < Lk).view(nb, B, 1)
        mmax = torch.where(realk, mb, torch.full_like(mb, -1e9)).amax(1)    # (nb, D) mantissa max
        mmin = torch.where(realk, mb, torch.full_like(mb, 1e9)).amin(1)
        ub = unit.view(nb, B, D)[:, 0, :]                                    # unit per block, channel
        kmax8 = (torch.floor(mmax / sh) + 1) * sh * ub                       # 8-bit, rounded UP
        kmin8 = torch.floor(mmin / sh) * sh * ub                             # 8-bit, rounded DOWN
        u_rest = rest.clamp(min=0) @ kmax8.T + rest.clamp(max=0) @ kmin8.T   # (Lq, nb)
        u_key = (u_sel + u_rest.repeat_interleave(B, dim=1)) * scale
        u_key = (u_key + 1e-6 * u_key.abs() + 1e-7).masked_fill(~valid, float("-inf"))
    elif mode == "tier":
        # TWO-LEVEL certified bound (memory saver):
        #  level 1 (cheap, ALL blocks): 8-bit per-channel min/max summary of each block,
        #          rounded OUTWARD -> one upper bound per block (Quest-like metadata, but safe)
        #  level 2 (only blocks level 1 cannot skip): the 8-bit plane of each key -> tight bound
        # Both are true upper bounds, so the certificate stays exact.
        sh = 256.0
        mb = m_int.view(nb, B, D)
        realk = (kpos < Lk).view(nb, B, 1)
        mmax = torch.where(realk, mb, torch.full_like(mb, -1e9)).amax(1)
        mmin = torch.where(realk, mb, torch.full_like(mb, 1e9)).amin(1)
        ub = unit.view(nb, B, D)[:, 0, :]
        kmax8 = (torch.floor(mmax / sh) + 1) * sh * ub
        kmin8 = torch.floor(mmin / sh) * sh * ub
        uc = (q.clamp(min=0) @ kmax8.T + q.clamp(max=0) @ kmin8.T) * scale   # (Lq, nb)
        uc = uc + 1e-6 * uc.abs() + 1e-7
        u_lo = uc.repeat_interleave(B, dim=1).masked_fill(~valid, float("-inf"))
        u_hi = _plane_ukey(q, m_int, unit, 8, scale, valid)
        u_key = u_lo
    elif mode.startswith("prog"):            # progressive: N-bit plane first, refine to 2N bits
        N = int(mode.replace("prog", ""))
        u_lo = _plane_ukey(q, m_int, unit, N, scale, valid)
        u_hi = _plane_ukey(q, m_int, unit, 2 * N, scale, valid)
        u_key = u_lo
    elif mode == "minmax":
        kb = kp.view(nb, B, D); real = (kpos < Lk).view(nb, B, 1)
        kmax = torch.where(real, kb, torch.full_like(kb, -1e30)).amax(1)
        kmin = torch.where(real, kb, torch.full_like(kb, 1e30)).amin(1)
        U = (q.clamp(min=0) @ kmax.T + q.clamp(max=0) @ kmin.T) * scale
    elif mode == "oracle":
        u_key = S.clone()
    else:                                    # lowbitN (separate low-bit copy of K)
        bits = int(mode.replace("lowbit", "")); qmax = 2 ** (bits - 1) - 1
        sk = kp.abs().max().clamp_min(1e-12) / qmax
        sq = q.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
        kq = torch.round(kp / sk) * sk; qq = torch.round(q / sq) * sq
        err = (sk / 2) * q.abs().sum(-1, keepdim=True) + (sq / 2) * kq.abs().sum(-1)[None, :]
        u_key = ((qq @ kq.T + err * 1.0001) * scale).masked_fill(~valid, float("-inf"))

    def block_bounds(uk):
        Ub = uk.view(Lq, nb, B).amax(-1)
        if CFG.get("mass", "block") == "perkey":           # sum of per-key bounds (free: already computed)
            Mb = torch.logsumexp(uk.view(Lq, nb, B), -1)
        else:                                               # n_b * exp(block max bound)
            Mb = Ub + logn
        return Ub.masked_fill(n_b == 0, float("-inf")), Mb.masked_fill(n_b == 0, float("-inf"))

    if u_key is not None:
        U, Mb = block_bounds(u_key)
    else:
        U = U.masked_fill(n_b == 0, float("-inf")); Mb = U + logn

    # ---- certificate weights (V range per block)
    cmode = CFG.get("cert", "basic")
    vabs = v_orig.abs().max().clamp_min(1e-12)
    if cmode in ("tight", "tight2"):
        # o - o_hat = sum_b f_b (vbar_b - o_hat); o_hat in [Vmin_d, Vmax_d]  =>  |err_d| <= sum_b f_b R_b
        vp_ = F.pad(v_orig, (0, 0, 0, pad)).view(nb, B, D)
        realv = (kpos < Lk).view(nb, B, 1)
        vmax_b = torch.where(realv, vp_, torch.full_like(vp_, -1e30)).amax(1)
        vmin_b = torch.where(realv, vp_, torch.full_like(vp_, 1e30)).amin(1)
        Vmax, Vmin = v_orig.amax(0), v_orig.amin(0)
        if cmode == "tight":
            R_b = torch.maximum(vmax_b - Vmin, Vmax - vmin_b).amax(-1).clamp_min(0)
        else:
            R_b = torch.maximum(vmax_b.amax(-1) - Vmin.min(), Vmax.max() - vmin_b.amin(-1)).clamp_min(0)
        logR = torch.log(torch.minimum(R_b, 2 * vabs) / (2 * vabs) + 1e-30)[None, :]
    else:
        logR = torch.zeros(1, nb, device=q.device)
    # V quantization error is a fixed, known amount: take it out of the eps budget
    eps_skip = eps - float(v_err) / float(vabs)

    # ---- 2. order
    local = (qpos // B).clamp(max=nb - 1)
    omode = CFG.get("order", "sorted")
    if CFG.get("prio_ext") is not None:      # shared order given by the GQA group (see quick_test "group")
        prio = CFG["prio_ext"].clone()
    elif omode == "sorted":
        prio = U.clone()
    elif omode == "bucket":
        bidx = torch.arange(nb, device=q.device, dtype=torch.float32)[None, :]
        prio = torch.floor(U * 1.4426950408889634) + bidx / (nb + 1)
    else:
        prio = torch.arange(nb, device=q.device, dtype=torch.float32)[None, :].expand(Lq, nb).clone()
        prio = prio.masked_fill(n_b == 0, float("-inf"))
    prio[:, 0] = float("inf")
    prio[torch.arange(Lq, device=q.device), local] = float("inf")
    order = prio.argsort(dim=1, descending=True)
    nforce = 1 + (local > 0).long()
    kidx = torch.arange(nb, device=q.device)[None, :]
    lse_s = lse_b.gather(1, order)
    Lk_pref = torch.logcumsumexp(lse_s, dim=1)

    def certify(Mb_):
        ub_s = (Mb_ + logR).gather(1, order).masked_fill(n_b.gather(1, order) == 0, float("-inf"))
        suf = torch.logcumsumexp(ub_s.flip(1), dim=1).flip(1)
        rem = torch.cat([suf[:, 1:], torch.full((Lq, 1), float("-inf"), device=q.device)], 1)
        ok = (2 * torch.exp(rem - Lk_pref) <= eps_skip) & (kidx + 1 >= nforce[:, None])
        ok[:, -1] = True
        k_stop = ok.float().argmax(dim=1) + 1
        return torch.zeros(Lq, nb, dtype=torch.bool, device=q.device).scatter(
            1, order, kidx.expand(Lq, nb) < k_stop[:, None])

    # ---- 3. certificate
    keep_b = certify(Mb)
    keep_lo = None
    if mode.startswith("prog") or mode == "tier":
        # pass 1 used N-bit bounds; blocks not skippable yet read the next N bits
        keep_lo = keep_b
        u_ref = torch.where(keep_lo.repeat_interleave(B, dim=1), u_hi, u_lo)
        U2, Mb2 = block_bounds(u_ref)
        keep_b = certify(Mb2)                 # bounds still valid for every block -> still certified
        U = U2
    bound_ok = bool(((Sb.amax(-1) <= U + 1e-4) | (n_b == 0)).all())

    keep = keep_b.repeat_interleave(B, dim=1) & valid
    vp = F.pad(v, (0, 0, 0, pad))
    out = torch.softmax(S.masked_fill(~keep, float("-inf")), dim=-1) @ vp
    exact = torch.softmax(S, dim=-1) @ F.pad(v_orig, (0, 0, 0, pad))
    err = ((out - exact).abs().amax(-1) / vabs)

    if CFG.get("debug"):
        CFG["dbg"] = dict(keep_b=keep_b, keep_lo=keep_lo, U=U, n_b=n_b, valid=valid, B=B, nb=nb, chmask=chmask)
    vb = n_b > 0
    st = dict(blocks_valid=vb.sum().item(), blocks_kept=(keep_b & vb).sum().item(),
              max_err=err.max().item(), violations=int((err > eps + 1e-6).sum()),
              bound_ok=bound_ok, rows=Lq, eps_skip=eps_skip)
    return out, st


# ------------------------------------------------------------------ hook into HF
CFG = {"eps": None, "B": 64}
STATS = {"blocks_valid": 0, "blocks_kept": 0, "max_err": 0.0, "violations": 0,
         "bound_ok": True, "rows": 0}

def quest_rows(q, k, v, scale, rho, B, q_offset=0):
    """Quest-style top-k for many query rows of ONE head (causal): per-block K min/max bound,
    keep sink + local + top-rho of the blocks. No guarantee. Returns (out, kept_frac)."""
    Lq, D = q.shape; Lk = k.shape[0]
    nb = (Lk + B - 1) // B; pad = nb * B - Lk
    kp, vp = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
    dev = q.device
    qpos = torch.arange(Lq, device=dev) + q_offset; kpos = torch.arange(nb * B, device=dev)
    valid = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] < Lk)
    nvb = valid.view(Lq, nb, B).any(-1)
    kb = kp.view(nb, B, D); real = (kpos < Lk).view(nb, B, 1)
    kmax = torch.where(real, kb, torch.full_like(kb, -1e30)).amax(1)
    kmin = torch.where(real, kb, torch.full_like(kb, 1e30)).amin(1)
    U = (q.clamp(min=0) @ kmax.T + q.clamp(max=0) @ kmin.T).masked_fill(~nvb, float("-inf"))
    U[:, 0] = float("inf"); U[torch.arange(Lq, device=dev), (qpos // B).clamp(max=nb - 1)] = float("inf")
    kk = (nvb.sum(1).float() * rho).ceil().clamp(min=2).long()            # budget per row (its own history)
    rank = U.argsort(dim=1, descending=True).argsort(dim=1)
    keep_b = (rank < kk[:, None]) & nvb
    keep = keep_b.repeat_interleave(B, dim=1) & valid
    S = (q @ kp.T) * scale
    out = torch.softmax(S.masked_fill(~keep, float("-inf")), -1) @ vp
    return out, (keep_b.sum() / nvb.sum()).item()


def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                 scale=None, enable_gqa=False, **kw):
    layer = CFG.get("_layer", 0); CFG["_layer"] = layer + 1           # attention calls come in layer order
    dense_layer = layer < CFG.get("dense_layers", 0)                   # Quest paper: first 2 layers exact
    T = CFG.get("sparse_last", 0)                                      # decode-only: only the last T rows sparse
    if (CFG["eps"] is None and CFG.get("method", "certa") != "quest") or dense_layer:
        return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    if T and query.shape[2] > T:
        # prompt rows exact (normal attention), last T rows (= generated tokens) use the method
        full = _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
        CFG["_layer"] -= 1
        tail = patched_sdpa(query[:, :, -T:], key, value, scale=scale, enable_gqa=enable_gqa)
        full = full.clone(); full[:, :, -T:] = tail
        return full
    Bsz, H, Lq, D = query.shape
    Hkv, Lk = key.shape[1], key.shape[2]
    scale = scale if scale is not None else 1 / math.sqrt(D)
    out = torch.empty_like(query, dtype=torch.float32)
    for b in range(Bsz):
        for h in range(H):
            hk = h // (H // Hkv)
            if CFG.get("method", "certa") == "quest":
                o, fr = quest_rows(query[b, h].float(), key[b, hk].float(), value[b, hk].float(),
                                   scale, CFG["rho"], CFG["B"], q_offset=Lk - Lq)
                out[b, h] = o; STATS["rows"] += 1; STATS["quest_kept"] = STATS.get("quest_kept", 0) + fr
                continue
            o, st = certified_head(query[b, h].float(), key[b, hk].float(), value[b, hk].float(),
                                   scale, CFG["eps"], CFG["B"], q_offset=Lk - Lq)
            out[b, h] = o
            for k_ in ("blocks_valid", "blocks_kept", "rows", "violations"):
                STATS[k_] += st[k_]
            STATS["max_err"] = max(STATS["max_err"], st["max_err"])
            STATS["bound_ok"] &= st["bound_ok"]
    return out.to(query.dtype)

F.scaled_dot_product_attention = patched_sdpa


# ------------------------------------------------------------------ experiment
@torch.no_grad()
def perplexity(model, chunks):
    nll, n = 0.0, 0
    T = CFG.get("sparse_last", 0)
    for ids in chunks:
        CFG["_layer"] = 0
        if T:
            labels = ids.clone(); labels[:, :-T] = -100                   # score only generated positions
            out = model(ids, labels=labels)
            nll += out.loss.item() * T; n += T
            continue
        out = model(ids, labels=ids)
        nll += out.loss.item() * (ids.numel() - 1); n += ids.numel() - 1
    return math.exp(nll / n)

def load_text(dataset, n_docs=3000):
    """Evaluation text: 'wikitext' (WikiText-103 test) or 'c4' (C4 English validation, streamed)."""
    from datasets import load_dataset
    if dataset == "c4":
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        docs = []
        for i, d in enumerate(ds):
            docs.append(d["text"])
            if i + 1 >= n_docs:
                break
        return "\n\n".join(docs)
    return "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"])


def reset_stats():
    for k_ in list(STATS):
        STATS[k_] = True if k_ == "bound_ok" else 0
    STATS["max_err"] = 0.0


def main():
    """End-to-end perplexity, every attention call replaced (same setup as the SG-DDF evaluation [24]):
    exact vs CERTA (guaranteed eps) vs Quest-style top-k (fixed budget, no guarantee)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--n_chunks", type=int, default=8)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--bound", default="plane8")
    ap.add_argument("--cert", default="tight2")
    ap.add_argument("--mass", default="perkey")
    ap.add_argument("--vbits", type=int, default=8)
    ap.add_argument("--quest", type=float, nargs="*", default=[0.25, 0.10])
    ap.add_argument("--dense_layers", type=int, default=0,
                    help="first N layers use exact attention for Quest AND CERTA (Quest paper uses 2)")
    ap.add_argument("--decode_only", type=int, default=0,
                    help="T>0: prompt exact, only the last T tokens use the method; ppl on those T tokens")
    a = ap.parse_args()
    CFG.update(bound=a.bound, cert=a.cert, mass=a.mass, vbits=a.vbits, order="bucket", B=a.block,
               dense_layers=a.dense_layers, sparse_last=a.decode_only)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    maxpos = getattr(model.config, "max_position_embeddings", a.ctx) or a.ctx
    ctx = min(a.ctx, maxpos)
    ids = tok(load_text(a.dataset), return_tensors="pt").input_ids[0]
    chunks = [ids[i*ctx:(i+1)*ctx].unsqueeze(0).to(dev) for i in range(a.n_chunks)]
    print(f"{a.model} on {a.dataset}: {a.n_chunks} chunks x {ctx} tokens"
          f"{f', first {a.dense_layers} layers exact' if a.dense_layers else ''}"
          f"{f', decode-only: last {a.decode_only} tokens' if a.decode_only else ''}")

    CFG.update(eps=None, method="certa")
    base = perplexity(model, chunks)
    res = {"model": a.model, "dataset": a.dataset, "ctx": ctx, "ppl_exact": base, "certa": [], "quest": []}
    print(f"  exact            ppl={base:.3f}")
    for eps in a.eps:
        reset_stats(); CFG.update(eps=eps, method="certa")
        ppl = perplexity(model, chunks)
        r = {"eps": eps, "ppl": ppl, "dppl": ppl - base,
             "skip_pct": 100 * (1 - STATS["blocks_kept"] / max(STATS["blocks_valid"], 1)),
             "worst_err": STATS["max_err"], "violations": STATS["violations"], "bound_ok": STATS["bound_ok"]}
        res["certa"].append(r)
        print(f"  CERTA eps={eps:<5} ppl={ppl:.3f} (+{ppl - base:.3f})  skip={r['skip_pct']:.1f}%  "
              f"worst err={100 * r['worst_err']:.3f}%  viol={r['violations']}  bound_ok={r['bound_ok']}")
    for rho in a.quest:
        reset_stats(); CFG.update(eps=None, method="quest", rho=rho)
        ppl = perplexity(model, chunks)
        kept = 100 * STATS.get("quest_kept", 0) / max(STATS["rows"], 1)
        res["quest"].append({"rho": rho, "ppl": ppl, "dppl": ppl - base, "kept_pct": kept})
        print(f"  Quest {int(rho * 100):>3d}%       ppl={ppl:.3f} (+{ppl - base:.3f})  kept={kept:.1f}% of blocks")
    CFG.update(eps=None, method="certa")
    out = f"ppl_{a.model.replace('/', '_')}_{a.dataset}_{ctx}_d{a.dense_layers}_t{a.decode_only}.json"
    json.dump(res, open(out, "w"), indent=2); print(f"saved {out}")

if __name__ == "__main__":
    main()
