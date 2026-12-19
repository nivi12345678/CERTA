#!/usr/bin/env bash
# ============================================================================
# run.sh  --  CERTA hardware project: everything from the terminal
# ----------------------------------------------------------------------------
#   ./run.sh gen [args]   make a test case in vectors/ (golden model); args go to gen_vectors.py
#   ./run.sh regress      15-case RTL regression with Icarus Verilog (no Vivado needed)
#   ./run.sh create       create the Vivado project  vivado_proj/certa.xpr
#   ./run.sh sim          Vivado xsim simulation of the current test case (PASS/FAIL)
#   ./run.sh synth        synthesis + reports/synth_*.rpt
#   ./run.sh impl         place & route + reports/impl_*.rpt + reports/hw_table.md
#   ./run.sh all          gen -> create -> sim -> synth -> impl -> table
#   ./run.sh open         open the project in the Vivado GUI
#   ./run.sh table        print the hardware results table again
#   ./run.sh clean        delete generated project/reports (keeps sources)
# Settings (optional):  CERTA_PART=<part>  CERTA_CLK_NS=<ns>  CERTA_JOBS=<n>  VIVADO=<path>
# ============================================================================
set -e
cd "$(dirname "$0")"
VIVADO="${VIVADO:-vivado}"
PY="${PYTHON:-python3}"

need_vivado() { command -v "$VIVADO" >/dev/null 2>&1 || { echo "Vivado not found. Run: source <Xilinx>/Vivado/<ver>/settings64.sh"; exit 1; }; }
vbatch() { need_vivado; "$VIVADO" -mode batch -nojournal -log "reports/vivado_$1.log" -source "scripts/$1.tcl"; }
ensure_vectors() { ls vectors/*.mem >/dev/null 2>&1 || $PY python/gen_vectors.py; }
ensure_project() { [ -f vivado_proj/certa.xpr ] || { ensure_vectors; vbatch create_project; }; }

mkdir -p reports vectors
cmd="${1:-help}"; shift || true
case "$cmd" in
  gen)      $PY python/gen_vectors.py "$@" ;;
  regress)  $PY python/run_regression.py "$@" ;;
  create)   ensure_vectors; vbatch create_project ;;
  sim)      ensure_project; vbatch run_sim
            if grep -q "TEST PASSED" reports/sim_simulate.log; then echo ">>> RTL SIMULATION: TEST PASSED"
            else echo ">>> RTL SIMULATION: TEST FAILED (see reports/sim_simulate.log)"; exit 1; fi ;;
  synth)    ensure_project; vbatch run_synth; $PY python/summarize_reports.py ;;
  impl)     ensure_project; vbatch run_impl;  $PY python/summarize_reports.py ;;
  all)      $PY python/gen_vectors.py "$@"; vbatch create_project; "$0" sim; vbatch run_synth; vbatch run_impl
            $PY python/summarize_reports.py ;;
  open)     need_vivado; [ -f vivado_proj/certa.xpr ] || { echo "no project yet: ./run.sh create"; exit 1; }
            "$VIVADO" vivado_proj/certa.xpr & ;;
  table)    $PY python/summarize_reports.py ;;
  clean)    rm -rf vivado_proj reports/* .Xil *.jou *.log *.str; echo "cleaned" ;;
  *)        sed -n '2,20p' "$0" ;;
esac
