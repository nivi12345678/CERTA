"""
certa_hw_fast.py -- the SAME bit-exact hardware algorithm as certa_golden.run(), but with the
dot products and exp2 done by numpy (fast enough to sit inside a real LLM forward pass).

Why: the RTL is proven bit-exact against certa_golden.py (15-case regression + 3 real heads).
This file is proven bit-exact against certa_golden.py (self-test below). So running the LLM with
this file = running the LLM with the chip's exact keep/skip decisions ("hardware-in-the-loop").

    python3 certa_hw_fast.py --selftest        (compares with certa_golden.run on random heads)
"""
import math, sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "certa_hw3", "python"), os.path.join(HERE, "..", "certa_hw3", "python")):
    if os.path.exists(os.path.join(p, "certa_golden.py")):
        sys.path.insert(0, p); break
import certa_golden as G

LUP = np.array(G.LUT_UP, dtype=np.int64)
LDN = np.array(G.LUT_DN, dtype=np.int64)
M31 = (1 << G.LOG2_FRAC) - 1


def _exp2_dn_vec(nd):
    I = nd >> G.LOG2_FRAC
    F = nd & M31
    fnz = (F != 0).astype(np.int64)
    g = np.where(fnz == 1, (1 << G.LOG2_FRAC) - F, 0)
    idx = g >> (G.LOG2_FRAC - G.LUT_BITS)
    sh = I + fnz
    out = LDN[idx] >> np.minimum(sh, 62)
    return np.where(sh >= 26, 0, out)


def run_fast(q, khi, klo, kexp, rf, num_keys, eps_fx):
    B = G.B
    q = np.asarray(q, dtype=np.int64)
    khi = np.asarray(khi, dtype=np.int64)[:num_keys]
    klo = np.asarray(klo, dtype=np.int64)[:num_keys]
    kexp = np.asarray(kexp, dtype=np.int64)
    nb = (num_keys + B - 1) // B
    nforce = 1 if nb == 1 else 2
    ck = np.repeat(kexp[:nb], B, axis=0)[:num_keys]                 # exponent code per key
    bop = (khi + (q > 0).astype(np.int64)) << 8
    u = ((q[None, :] * bop) << ck).sum(1)                           # phase A bound scores
    s = ((q[None, :] * (khi * 256 + klo)) << ck).sum(1)             # phase B exact scores
    # ---- phase A (sequential, scalar ints -- identical to the golden model)
    ref = None; meta = []; Macc = Ub = None
    ul = [int(x) for x in u]
    for k in range(num_keys):
        b, first = k // B, (k % B == 0)
        last = (k % B == B - 1) or (k == num_keys - 1)
        uk = ul[k]
        kc = -((-uk) >> G.LOG2_FRAC)
        ref_new = kc if ref is None else max(ref, kc)
        delta = 0 if ref is None else ref_new - ref
        m = G.exp2_dir((ref_new << G.LOG2_FRAC) - uk, up=True)
        if first:
            Macc, Ub = m, uk
        else:
            Macc, Ub = G.ceil_shift(Macc, delta) + m, max(Ub, uk)
        ref = ref_new
        if last:
            meta.append(((Macc * rf[b] + 255) >> 8, ref, Ub >> G.LOG2_FRAC))
    rfin = ref
    Mf, bucket = [0] * nb, [0] * nb
    hist = [0] * G.N_BUCKETS; S = 0
    forced = lambda b: b == 0 or b == nb - 1
    for b in range(nb - 1, -1, -1):
        Mp, refb, ubf = meta[b]
        Mf[b] = G.ceil_shift(Mp, rfin - refb); S += Mf[b]
        bucket[b] = min(G.N_BUCKETS - 1, rfin - ubf)
        if not forced(b): hist[bucket[b]] += 1
    pos = [0] * G.N_BUCKETS
    for i in range(1, G.N_BUCKETS): pos[i] = pos[i - 1] + hist[i - 1]
    order = [0] * (nb - nforce)
    for b in range(nb - 1, -1, -1):
        if not forced(b):
            order[pos[bucket[b]]] = b; pos[bucket[b]] += 1
    emit = [0] + ([nb - 1] if nb > 1 else []) + order
    # ---- phase B: exact mass per key (vectorised), per block sums, certificate (scalar)
    e = _exp2_dn_vec((np.int64(rfin) << G.LOG2_FRAC) - s)
    Lblk = np.zeros(nb * B, dtype=np.int64); Lblk[:num_keys] = e
    Lblk = [int(x) for x in Lblk.reshape(nb, B).sum(1)]
    L, kept, stopped = 0, [], False
    for i, b in enumerate(emit):
        L += Lblk[b]; S -= Mf[b]; kept.append(b)
        if i + 1 == nb: break
        if i + 1 >= nforce and (S << 17) <= L * eps_fx:
            stopped = True; break
    return dict(nb=nb, kept=kept, n_kept=len(kept), exact_fallback=0 if stopped else 1)


def keep_blocks(qf, Kf, Vf, scale, eps):
    """float q (D,), K/V (L,D) -> list of kept block ids, exactly as the chip decides."""
    hw = G.to_hw(qf, Kf, Vf, scale, eps)
    return run_fast(hw["q"], hw["khi"], hw["klo"], hw["kexp"], hw["rf"], hw["num_keys"], hw["eps_fx"])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    bad = 0
    for t in range(40):
        L = int(rng.integers(1, 1500)); eps = float(rng.choice([0.001, 0.01, 0.05, 0.2]))
        K = rng.normal(size=(L, 64)) * rng.uniform(0.2, 4); V = rng.normal(size=(L, 64))
        qf = rng.normal(size=64) * rng.uniform(0.2, 3)
        if t % 3 == 0: K[int(rng.integers(0, L))] += qf * 3          # a strong "sink"
        hw = G.to_hw(qf, K, V, 1 / 8, eps)
        a = G.run(hw["q"], hw["khi"], hw["klo"], hw["kexp"], hw["rf"], hw["num_keys"], hw["eps_fx"])
        b = run_fast(hw["q"], hw["khi"], hw["klo"], hw["kexp"], hw["rf"], hw["num_keys"], hw["eps_fx"])
        ok = a["kept"] == b["kept"] and a["exact_fallback"] == b["exact_fallback"]
        bad += not ok
    print(f"SELFTEST certa_hw_fast vs certa_golden: 40 random heads, {40 - bad} identical, {bad} different")
