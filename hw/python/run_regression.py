"""
run_regression.py -- many test cases through the RTL with Icarus Verilog (quick, no Vivado).

Each case: generate vectors (golden model) -> simulate RTL -> compare bit-exactly.
Covers edge cases (1 key, partial blocks, single block, max size 8192 keys),
the exact-fallback path (tiny eps), weak/strong attention sinks, and random seeds.

Run:  python3 python/run_regression.py            (needs iverilog + vvp on PATH)
      python3 python/run_regression.py --quick
"""
import argparse, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
RTL = sorted(os.path.join(ROOT, "rtl", f) for f in os.listdir(os.path.join(ROOT, "rtl")) if f.endswith(".v"))
TB = os.path.join(ROOT, "tb", "tb_certa_top.v")

CASES = [  # (keys, eps, seed, sink)
    (1, 0.05, 1, 30), (7, 0.05, 2, 30), (8, 0.01, 3, 30), (9, 0.05, 4, 30), (16, 0.05, 5, 30),
    (17, 0.01, 6, 30), (300, 0.05, 7, 30), (300, 0.001, 8, 30), (1000, 0.01, 9, 5),
    (2048, 0.05, 10, 30), (2048, 0.01, 11, 40), (4096, 0.05, 12, 20), (4093, 0.02, 13, 30),
    (8192, 0.05, 14, 30), (8192, 0.01, 15, 50),
]
QUICK = CASES[:9]


def sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if not shutil.which("iverilog"):
        sys.exit("iverilog not found (install: sudo apt install iverilog), or use ./run.sh sim (Vivado)")
    work = tempfile.mkdtemp(prefix="certa_reg_")
    r = sh(["iverilog", "-g2005", "-o", os.path.join(work, "sim.vvp")] + RTL + [TB], work)
    if r.returncode:
        sys.exit("compile failed:\n" + r.stderr)
    cases = QUICK if a.quick else CASES
    fails = 0
    print(f"{'keys':>5s} {'eps':>6s} {'seed':>4s} | {'blocks':>6s} {'kept':>5s} {'skip%':>6s} {'fallback':>8s} "
          f"{'err/eps':>7s} {'cycles':>8s} | result")
    for keys, eps, seed, sink in cases:
        d = os.path.join(work, f"k{keys}_e{eps}_s{seed}")
        g = sh([sys.executable, os.path.join(HERE, "gen_vectors.py"), "--keys", str(keys), "--eps", str(eps),
                "--seed", str(seed), "--sink", str(sink), "--out", d], ROOT)
        if g.returncode:
            print(g.stdout, g.stderr); fails += 1; continue
        s = sh(["vvp", "-n", os.path.join(work, "sim.vvp")], d)
        ok = "TEST PASSED" in s.stdout
        info = dict(l.split(": ", 1) for l in open(os.path.join(d, "case_info.txt")).read().splitlines())
        res = dict(l.split(" ", 1) for l in open(os.path.join(d, "rtl_result.txt")).read().splitlines() if " " in l)
        print(f"{keys:5d} {eps:6.3f} {seed:4d} | {info['blocks']:>6s} {info['blocks_kept']:>5s} "
              f"{info['blocks_skipped_pct']:>6s} {info['exact_fallback']:>8s} {info['float_check_error_over_eps']:>7s} "
              f"{res.get('cycles', '?'):>8s} | {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails += 1
            print("\n".join(l for l in s.stdout.splitlines() if "[tb]" in l))
    print(f"\n{len(cases) - fails}/{len(cases)} cases passed  (work dir: {work})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
