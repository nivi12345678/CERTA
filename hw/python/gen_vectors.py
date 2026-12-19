"""
gen_vectors.py -- write one test case for the RTL testbench + the golden answers.

Sources:
  --source synthetic  (default) LLM-like data: outlier key channels, an attention sink,
                       a few relevant keys. No downloads needed.
  --source npz FILE    a real attention head captured with python/dump_head.py
                       (arrays q[D], K[L,D], V[L,D], scale)

Output folder (default: vectors/) gets:
  q.mem khi.mem klo.mem kexp.mem rf.mem params.mem     -> inputs for tb_certa_top.v
  expected_kept.mem expected_stats.mem                  -> golden answers
  case_info.txt                                         -> human-readable summary + float check

Examples:
  python3 python/gen_vectors.py
  python3 python/gen_vectors.py --keys 4096 --eps 0.01 --seed 3
  python3 python/gen_vectors.py --source npz --npz qwen_L12_H3.npz --eps 0.05
"""
import argparse, os, sys, time
import numpy as np
import certa_golden as g


def synthetic(keys, seed, sink):
    r = np.random.default_rng(seed)
    qd = r.normal(size=g.D); qd /= np.linalg.norm(qd)
    q = r.normal(size=g.D) * 0.5 + qd * 2.0
    K = r.normal(size=(keys, g.D)) * 0.8
    K[:, [3, 17, 41]] *= 20.0                        # outlier channels (as in real LLM keys)
    K[0] += qd * sink                                # attention sink
    idx = r.integers(0, keys, 6)
    K[idx] += qd * sink * 0.6                        # a few relevant keys
    V = r.normal(size=(keys, g.D))
    return q, K, V, 1.0 / np.sqrt(g.D)


def hexw(vals, bits):
    """pack a list of ints (channel 0 = LSB) into one hex word."""
    word = 0
    for i, v in enumerate(vals):
        word |= (int(v) & ((1 << bits) - 1)) << (i * bits)
    nhex = (len(vals) * bits + 3) // 4
    return f"{word:0{nhex}x}"


def write_case(out, hw, res, info):
    os.makedirs(out, exist_ok=True)
    w = lambda name, lines: open(os.path.join(out, name), "w").write("\n".join(lines) + "\n")
    w("q.mem",    [hexw(hw["q"], 16)])
    w("khi.mem",  [hexw(r, 8) for r in hw["khi"]])
    w("klo.mem",  [hexw(r, 8) for r in hw["klo"]])
    w("kexp.mem", [hexw(r, 4) for r in hw["kexp"]])
    w("rf.mem",   [f"{x:03x}" for x in hw["rf"]])
    w("params.mem", [f"{hw['num_keys']:08x}", f"{hw['eps_fx']:08x}"])
    w("expected_kept.mem", [f"{b:04x}" for b in res["kept"]])
    tc = lambda v, bits: v & ((1 << bits) - 1)
    w("expected_stats.mem", [f"{res['n_kept']:016x}", f"{res['exact_fallback']:016x}",
                             f"{res['S_total']:016x}", f"{res['S_final']:016x}",
                             f"{res['L_final']:016x}", f"{tc(res['ref_final'], 24):016x}"])
    w("case_info.txt", [f"{k}: {v}" for k, v in info.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "npz"])
    ap.add_argument("--npz", default=None)
    ap.add_argument("--keys", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sink", type=float, default=30.0)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "vectors"))
    a = ap.parse_args()

    if a.source == "npz":
        z = np.load(a.npz)
        q, K, V, scale = z["q"], z["K"], z["V"], float(z["scale"])
        assert K.shape[1] == g.D, f"head dim must be {g.D}"
    else:
        q, K, V, scale = synthetic(a.keys, a.seed, a.sink)
    assert 1 <= K.shape[0] <= g.KMAX, f"1..{g.KMAX} keys supported"

    t0 = time.time()
    hw = g.to_hw(q, K, V, scale, a.eps)
    res = g.run(hw["q"], hw["khi"], hw["klo"], hw["kexp"], hw["rf"], hw["num_keys"], hw["eps_fx"])
    err = g.float_check(hw, res, V)
    info = {
        "source": a.source if a.source == "synthetic" else a.npz,
        "num_keys": hw["num_keys"], "blocks": res["nb"], "eps": a.eps, "eps_fx": hw["eps_fx"],
        "blocks_kept": res["n_kept"],
        "blocks_skipped_pct": round(100 * (1 - res["n_kept"] / res["nb"]), 2),
        "exact_fallback": res["exact_fallback"],
        "float_check_error_over_eps": round(err / a.eps, 4),
        "guarantee_holds": err <= a.eps,
        "ref_final": res["ref_final"], "S_total": res["S_total"],
        "S_final": res["S_final"], "L_final": res["L_final"],
    }
    write_case(a.out, hw, res, info)
    print(f"[gen] {info['source']}: {hw['num_keys']} keys, {res['nb']} blocks, eps={a.eps} -> "
          f"kept {res['n_kept']} ({info['blocks_skipped_pct']}% skipped), "
          f"error/eps={info['float_check_error_over_eps']}  guarantee={'OK' if info['guarantee_holds'] else 'VIOLATED'}"
          f"  -> {os.path.normpath(a.out)}  ({time.time() - t0:.1f}s)")
    if not info["guarantee_holds"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
