# CERTA artifact

Artifact for the paper *CERTA: Certified Key-Value Cache Skipping for Language Model Decoding in Hardware*
(anonymous submission). It contains the RTL, the bit-exact reference models and the scripts used for every
table and figure.

## Layout

| Folder | Contents |
|---|---|
| `hw/rtl/` | Verilog-2005 RTL of CERTA (top, bound engine, order unit, certifier, dot unit, exp2 tables, RAM) |
| `hw/dot_variants/` | The five bit-exact dot-unit variants m0, m1, m2, m3 (chains of 4) and m3_cl8 (chains of 8), plus an equivalence testbench |
| `hw/tb/`, `hw/vectors/` | Top-level testbench and test vectors |
| `hw/scripts/` | Vivado scripts (project, simulation, synthesis, implementation) |
| `hw/python/` | Vector generation, regression and report summarization |
| `eval/certa_golden.py` | Bit-exact integer reference model of the RTL (identical copy in `hw/python/`) |
| `eval/certa_hw_fast.py` | Vectorized reference model with identical decisions (chip-in-the-loop) |
| `eval/` | Tracing, Quest, perplexity, confidence-interval, drift and LongBench scripts |
| `results/logs/` | Output of the runs reported in the paper |

## Requirements

* Python 3.10, `torch`, `transformers`, `datasets`, `numpy`
* Vivado 2023.1 (ZCU104: xczu7ev-ffvc1156-2, Artix-7: xc7a200t-sbg484-1), or Icarus Verilog for simulation
* Models are downloaded from HuggingFace: `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B(-Instruct)`,
  `HuggingFaceTB/SmolLM2-360M`, `HuggingFaceTB/SmolLM2-1.7B`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `gpt2`

All model-level runs in the paper used a CPU only (`--device cpu`).

## Reproducing the paper

| Paper item | Command (from the folder shown) |
|---|---|
| Tables I and IX (dot-unit variants, post-route) | `hw/`: `bash run_variants.sh` |
| Table III (RTL vs. cycle model), real traces, Table VIII | `hw/`: `bash run.sh` and `python3 python/run_regression.py` |
| Fast model equals reference model (40 heads) | `eval/`: `python3 certa_hw_fast.py --selftest` |
| Section III, Table V, Figures 5 and 6 (traffic, worst-case error, Quest, scan precision) | `eval/`: `python3 certified_attention.py --model <model> --ctx 8192 --eps 0.01 0.05` |
| Table VI, Quest rows | `eval/`: `python3 certified_attention.py --model Qwen/Qwen2.5-0.5B --dataset {wikitext,c4} --ctx 2048 --n_chunks 8 --eps 0.05 --quest 0.25 0.10 --decode_only 32` |
| Table VI, CERTA rows, and confidence intervals | `eval/`: `python3 e2e_ci.py --model Qwen/Qwen2.5-0.5B --dataset {wikitext,c4} --ctx 2048 --chunks 8 --T 32 --eps 0.05 --device cpu --methods exact certa certa_hw` (GPT-2: `--model gpt2 --dataset wikitext --ctx 1024`) |
| Hidden-state drift across layers (Results B) | `eval/`: `python3 e2e_drift.py --model Qwen/Qwen2.5-0.5B --dataset wikitext --ctx 2048 --chunks 2 --T 32 --eps 0.05 --device cpu` |
| Table X (softmax stage after CERTA) | `eval/`: `python3 e2e_compare.py --model <model> --dataset <dataset> --ctx 2048 --chunks 8 --T 32 --device cpu` |
| Table VII (LongBench) | `eval/`: `python3 longbench_test.py --model Qwen/Qwen2.5-1.5B-Instruct` |
| Table IV, Figure 4 (analytical model) | Equations (9) and (10) of the paper, C = N + 2n_b + 9k + c0 and B = 64N + 1024k + 132n_b |

Exact numbers can differ slightly between CPU types because of floating-point ordering in the
model itself, while the CERTA decisions of `certa_hw_fast.py` are integer and deterministic.
