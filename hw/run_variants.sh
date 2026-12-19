#!/usr/bin/env bash
# ============================================================================
# run_variants.sh -- build and test every dot-unit version in Vivado, then
#                    print one comparison table.
#
#   cd hw
#   place the 3 real attention-head traces (qwen_*.npz, from eval/certified_attention.py tracing) here
#   source <Xilinx>/Vivado/2023.1/settings64.sh
#   bash run_variants.sh                    all 4 versions  (~30-40 min)
#   bash run_variants.sh m3_cascade         just one
#
# Versions (dot_variants/):
#   m0_baseline  today's design (shift after multiply, LUT adder tree)
#   m1_qshift    method 1: shift the query before multiply
#   m2_split     method 1+2: + split each product into hi/lo halves (1 DSP each)
#   m3_cascade   method 1+2+3: + do the additions inside DSP chains (4 DSPs per chain)
#   m3_cl8       same as m3 with 8 DSPs per chain
#
# Artix-7:  CERTA_PART=xc7a200tsbg484-1 CERTA_CLK_NS=8.0 RESULTS=results_artix7 \
#           bash run_variants.sh m0_baseline m3_cascade m3_cl8
#
# For each version: 3 real heads simulated (must keep the same blocks and PASS),
# then place & route at 5 ns on the ZCU104 chip. Results -> results/<version>/
# Nothing outside this folder is touched.
# ============================================================================
set -u
cd "$(dirname "$0")"
ROOT="$(pwd)"
CLK="${CERTA_CLK_NS:-5.0}"
VERS="${*:-m0_baseline m1_qshift m2_split m3_cascade m3_cl8}"
RES="${RESULTS:-results}"          # e.g. RESULTS=results_artix7
HEADS="qwen_L12_H3 qwen_L4_H0 qwen_L20_H7"
mkdir -p "$RES"

for v in $VERS; do
  echo; echo "################ $v ################"
  W="$ROOT/work/$v"; R="$ROOT/$RES/$v"
  rm -rf "$W" "$R"; mkdir -p "$W" "$R"
  cp -r rtl tb python scripts constraints run.sh "$W"/ 2>/dev/null
  cp "dot_variants/$v.v" "$W/rtl/certa_dot_unit.v"
  cd "$W"
  for h in $HEADS; do
    if [ ! -f "$ROOT/$h.npz" ]; then echo "  (skip $h: $h.npz not in $ROOT)"; continue; fi
    rm -rf vivado_proj vectors/*
    python3 python/gen_vectors.py --source npz --npz "$ROOT/$h.npz" --eps 0.05 | tee "$R/gen_$h.txt"
    CERTA_CLK_NS=$CLK ./run.sh create > /dev/null
    ./run.sh sim > "$R/sim_run_$h.txt" 2>&1
    cp reports/sim_simulate.log "$R/sim_$h.log" 2>/dev/null
    grep -E "\[tb\]|TEST" "$R/sim_$h.log" | sed "s/^/  $h: /"
  done
  echo "  implementing at $CLK ns ..."
  CERTA_CLK_NS=$CLK ./run.sh impl > "$R/impl_run.txt" 2>&1
  cp reports/summary.txt reports/hw_table.md reports/impl_utilization_hier.rpt \
     reports/impl_utilization.rpt reports/impl_timing.rpt reports/impl_power.rpt "$R"/ 2>/dev/null
  grep -E "wns|fmax" "$R/summary.txt" | sed 's/^/  /'
  cd "$ROOT"
done

# ---------------------------------------------------------------- comparison table
python3 - "$ROOT/$RES" <<'PY' | tee "$ROOT/$RES/COMPARISON.txt"
import os, re, sys
res = sys.argv[1]
def val(md, key):
    m = re.search(r"\|\s*" + re.escape(key) + r"\s*\|\s*([^|]+)\|", md)
    return m.group(1).strip() if m else "-"
def dot_luts(p):
    try:
        for line in open(p):
            if "u_dot" in line:
                c = [x.strip() for x in line.split("|")]
                return c[3]
    except OSError: pass
    return "-"
def sims(d):
    out = []
    for f in sorted(os.listdir(d)):
        if f.startswith("sim_") and f.endswith(".log"):
            t = open(os.path.join(d, f)).read()
            k = re.search(r"kept (\d+) / (\d+)\s+\((\d+) cycles\)", t)
            ok = "PASS" if "TEST PASSED" in t else "FAIL"
            out.append(f"{f[4:-4].replace('qwen_','')}:{k.group(1)}/{k.group(2)},{k.group(3)}cyc,{ok}" if k else f"{f[4:-4]}:{ok}")
    return out
print(f"{'version':14s} {'LUTs':>7s} {'dotLUT':>7s} {'FFs':>6s} {'DSPs':>5s} {'BRAM':>5s} {'WNS ns':>7s} {'Fmax':>7s} {'dynW':>6s}")
for v in ["m0_baseline", "m1_qshift", "m2_split", "m3_cascade", "m3_cl8"]:
    d = os.path.join(res, v)
    if not os.path.isdir(d): continue
    md = open(os.path.join(d, "hw_table.md")).read() if os.path.exists(os.path.join(d, "hw_table.md")) else ""
    print(f"{v:14s} {val(md,'LUTs'):>7s} {dot_luts(os.path.join(d,'impl_utilization_hier.rpt')):>7s} "
          f"{val(md,'registers'):>6s} {val(md,'DSPs'):>5s} {val(md,'block RAM tiles'):>5s} "
          f"{val(md,'WNS (ns)'):>7s} {val(md,'Fmax (MHz)'):>7s} {val(md,'dynamic power (W)'):>6s}")
    print("               sims: " + "  ".join(sims(d)))
print("\nAll versions must show the SAME kept blocks on every head and PASS (bit-exact).")
PY
echo; echo "Saved: $ROOT/$RES/COMPARISON.txt"
