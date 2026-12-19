# CERTA artifact

Artifact for the paper *CERTA: Certified Key-Value Cache Skipping for Language Model Decoding in Hardware*
(anonymous submission). It contains the RTL of CERTA, its bit-exact reference models and the evaluation code.

## Layout

| Folder | Contents |
|---|---|
| `hw/rtl/` | Verilog-2005 RTL of CERTA (top, bound engine, order unit, certifier, dot unit, exp2 tables, RAM) |
| `hw/dot_variants/` | The five bit-exact dot-unit variants: m0 (baseline), m1 (query shift), m2 (hi/lo split), m3 (DSP chains of 4) and m3_cl8 (chains of 8), with an equivalence testbench |
| `hw/tb/`, `hw/vectors/` | Top-level testbench and test vectors |
| `hw/python/` | Vector generation and RTL regression |
| `eval/certa_golden.py` | Bit-exact integer reference model of the RTL (identical copy in `hw/python/`) |
| `eval/certa_hw_fast.py` | Vectorized reference model with identical decisions, used for chip-in-the-loop evaluation |
| `eval/` | Attention tracing, Quest re-implementation, H-FA emulation, perplexity, confidence-interval, drift and LongBench code |

## Requirements

* Python 3.10 with `numpy`; `torch`, `transformers` and `datasets` for the model-level code
* Icarus Verilog 12 for RTL simulation
* Models are downloaded from HuggingFace: `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B(-Instruct)`,
  `HuggingFaceTB/SmolLM2-360M`, `HuggingFaceTB/SmolLM2-1.7B`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `gpt2`

All model-level runs in the paper used a CPU only (`--device cpu`).

## Quick checks (no GPU, no model download)

| Check | Command | Expected output |
|---|---|---|
| Fast model equals reference model on 40 random heads | `cd eval && python3 certa_hw_fast.py --selftest` | `40 identical, 0 different` |
| RTL regression, 15 cases from 1 to 8,192 tokens | `cd hw && python3 python/run_regression.py` | `15/15 cases passed` |
| Dot-unit variants versus exact arithmetic | `cd hw/dot_variants && iverilog -g2005 -DVNAME='"m3_cascade"' -o t.vvp m3_cascade.v tb_dot_equiv.v && vvp t.vvp` (repeat for each variant) | `17144 results checked, 0 mismatches` |

The regression is bit-exact for every case and matches the cycle counts of Table III for 1,000 tokens or
more. For the short exact-fallback cases, Icarus Verilog reports one cycle more than Table III, with the
same retained blocks and statistics.

## Model-level evaluation

| Paper item | Command (from `eval/`) |
|---|---|
| Section III, Table V, Figures 5 and 6 | `python3 certified_attention.py --model <model> --ctx 8192 --eps 0.01 0.05` |
| Table VI, Quest rows | `python3 certified_attention.py --model Qwen/Qwen2.5-0.5B --dataset {wikitext,c4} --ctx 2048 --n_chunks 8 --eps 0.05 --quest 0.25 0.10 --decode_only 32` |
| Table VI, CERTA rows, confidence intervals | `python3 e2e_ci.py --model Qwen/Qwen2.5-0.5B --dataset {wikitext,c4} --ctx 2048 --chunks 8 --T 32 --eps 0.05 --device cpu --methods exact certa certa_hw` (GPT-2: `--model gpt2 --dataset wikitext --ctx 1024`) |
| Hidden-state drift across layers | `python3 e2e_drift.py --model Qwen/Qwen2.5-0.5B --dataset wikitext --ctx 2048 --chunks 2 --T 32 --eps 0.05 --device cpu` |
| Table X, softmax stage after CERTA | `python3 e2e_compare.py --model <model> --dataset <dataset> --ctx 2048 --chunks 8 --T 32 --device cpu` |
| Table VII, LongBench | `python3 longbench_test.py --model Qwen/Qwen2.5-1.5B-Instruct` |
| Table IV, Figure 4 | Equations (9) and (10) of the paper |

Perplexity values can differ slightly between CPU types because of floating-point ordering in the model,
while the decisions of `certa_hw_fast.py` are integer and deterministic.

## FPGA implementation

The implementation results (Tables I and IX) were obtained with Vivado 2023.1, placed and routed out of
context on the xczu7ev-ffvc1156-2 (ZCU104) at a 5 ns target and on the xc7a200t-sbg484-1 (Artix-7) at a
15 ns target, with `certa_top` as the top module and the dot-unit variant copied to `hw/rtl/certa_dot_unit.v`.oint ordering in the
model itself, while the CERTA decisions of `certa_hw_fast.py` are integer and deterministic.
