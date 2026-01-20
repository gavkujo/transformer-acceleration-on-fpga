# Milestone 8: KR260 Deployment + Live Application

**Goal:** The transformer stops being a simulation and becomes a product.

---

## Overview

Milestone 8 assembles the full-stack pipeline across KR260's PS (ARM Cortex-A53)
and PL (Programmable Logic / FPGA fabric):

```
Token → Python PS ──────────────────────────── Python PS → Next token
         │                                              │
         │ embed(tok)       [vocab × D_MODEL INT4]      │
         │ Q/K/V projection [3 × D_MODEL²   INT4 matmul]│
         │                                              │
         └───────────► M7 IP (PL fabric) ──────────────┘
                        INT4 block-sparse attention
                        676–1444 cycles @ 136.99 MHz
                        (10.5 μs  per token, worst case)
                                │
                          output[D_MODEL]
                                │
                    output projection (PS)
                    FFN: 32→64→32 (PS, ReLU)
                    LM head → argmax → next token
```

---

## The Demo: Character-Level Language Model

A 1-layer INT4 transformer generates text one character at a time, autoregressively.

**Vocabulary:** 64 printable ASCII characters (space through `_`, 0x20–0x5F)  
**Architecture:** D_MODEL=32, HEADS=4, FFN_DIM=64, WINDOW=8 (block-sparse)  
**Weights:** deterministic random INT4 (seed=42) with hand-crafted bigram bias  
(Weights are not trained; the model demonstrates the pipeline, not language understanding)

### Software mode (no board, runs anywhere)

```bash
cd milestone8_deployment/host
python character_lm_demo.py
```

Expected output:
```
╔══════════════════════════════════════════════════════════╗
║   M8: Tiny Transformer — Character-Level LM Demo         ║
╚══════════════════════════════════════════════════════════╝
  Mode        : SOFTWARE
  Feeding 11 prompt tokens... done  (2.1 ms)

  [OUTPUT]
  ──────────────────────────────────────────────────────────
  THE FPGA IS ...generated characters...

  Per-token latency:
    QKV projection  (PS ARM)  │  38.6 μs │ 13.8% │ ████
    Attention       (PL FPGA) │ 185.1 μs │ 66.0% │ ████████████████████
    FFN + residual  (PS ARM)  │  18.9 μs │  6.7% │ ██
    LM head + sample(PS ARM)  │  36.3 μs │ 12.9% │ ████
    Total                     │ 280 μs   │  100% │
  Projected FPGA speedup: 17.6×
```

---

## Build: HLS → IP → Vivado → Bitstream

```
HLS synthesis (M7)          Vivado block design         Bitstream
vitis_hls -f synth.tcl  →   vivado -source bd.tcl  →   transformer_kr260.bit
         │                          │
  int4_sparse_attention.v    Zynq MPSoC + SmartConnect
  (676–1444 cycles)          + M7 IP + AXI-Lite
```

### One-command full build

```bash
cd milestone8_deployment
bash scripts/build_m8_vivado.sh
```

Stages:
1. **HLS synthesis** — re-synthesises M7 IP for KR260 (5–10 min)
2. **IP export** — packages Verilog RTL as Vivado IP catalogue entry
3. **Vivado synthesis + P&R + bitstream** — creates `.bit` + `.hwh` (20–40 min)
4. **Weight generation** — creates `models/weights/*.npy` (< 5 sec)

### Individual steps

```bash
# HLS only (re-export IP)
bash scripts/build_m8_vivado.sh --hls-only

# Skip Vivado (weights + IP only)
bash scripts/build_m8_vivado.sh --no-vivado

# Weights only
bash scripts/build_m8_vivado.sh --weights
```

---

## KR260 Deployment

### 1. Transfer to board

```bash
TARGET=xilinx@<BOARD_IP>
scp host/transformer_kr260.bit  $TARGET:~/transformer/
scp host/transformer_kr260.hwh  $TARGET:~/transformer/
scp host/*.py                   $TARGET:~/transformer/
scp -r models/weights/          $TARGET:~/transformer/
```

### 2. Install PYNQ (if not present)

```bash
pip install pynq --no-build-isolation
```

### 3. Run the demo

```bash
# Basic run
python character_lm_demo.py --bitstream transformer_kr260.bit

# Custom prompt
python character_lm_demo.py --bitstream transformer_kr260.bit \
    --prompt "FPGA ACCELERATION" --length 120 --temperature 0.6

# Greedy decoding (deterministic)
python character_lm_demo.py --bitstream transformer_kr260.bit --temperature 0

# Benchmark
python character_lm_demo.py --bitstream transformer_kr260.bit --bench
```

### 4. Expected on-board timing

Based on M7 synthesis results (676–1444 cycles @ 136.99 MHz):

| Metric | Value |
|---|---|
| Attention latency (t=0) | 4.9 μs |
| Attention latency (t≥7, full window) | **10.5 μs** |
| PS QKV projection (ARM A53, numpy) | ~15–30 μs |
| PS FFN (numpy) | ~10–20 μs |
| **End-to-end per token** | **~40–60 μs** |
| **Sustained throughput** | **~17,000–25,000 tokens/s** |

### 5. Power measurement

The demo reads live power from the KR260 INA260 power monitor when available:

```bash
# Manual power read (on board):
cat /sys/bus/platform/drivers/ina2xx/ina260-u14/power1_input
# Output: 3500000  → 3.5 W
```

Expected PL power for this design: **2–4 W** total board power.

---

## Architecture Details

### PS/PL partition rationale

| Task | Why PS (ARM) | Why PL (FPGA) |
|---|---|---|
| Embedding lookup | Random access, vocab table too small for BRAM savings | — |
| QKV projection | 32×32 INT4 matmul: 3072 MACs, fast on NEON SIMD | — |
| **Attention** | — | **Critical path: inner loop over W×D_HEAD, INT4 MACs, BRAM cache** |
| FFN | 32×64 + 64×32 INT4: 8192 MACs, adequate on A53 | Could offload in M9 |
| Sampling | Probabilistic, sequential | — |

By offloading only the attention to PL, the bitstream is minimal (14 BRAM, 13 DSP)
and the full pipeline can run a 120-char generation in ~7 ms.

### Block design topology

```
                                                    ┌─────────────────────┐
 PS ARM A53 ─── M_AXI_HPM0_FPD ─── AXI Interconnect ─► s_axi_control      │
                                                    │  int4_sparse_attn   │
 PS HP0 (64-bit, 4 GB/s) ─── AXI SmartConnect ────►  m_axi_gmem0..5  │
                (S_AXI_HP0_FPD)         6 channels │  (Q/K/V data)        │
                                                    └─────────────────────┘
```

### Cache management

M7 supports MAX_SEQ_LEN=32 but uses only the last WINDOW_SIZE=8 tokens.
When the cache fills, `compact_cache()` retains only the last 7 rows and
resets `cache_len=7`.  This is correct because the attention window never
needs tokens older than `t - W + 1`.

---

## File Structure

```
milestone8_deployment/
├── host/
│   ├── transformer_driver.py     — PYNQ overlay driver (+ numpy fallback)
│   ├── transformer.py            — full 1-layer transformer model
│   ├── character_lm_demo.py      — interactive demo (run this)
│   ├── transformer_kr260.bit     — generated bitstream (after build)
│   └── transformer_kr260.hwh     — hardware handoff file for PYNQ
├── models/
│   ├── initialize_weights.py     — deterministic INT4 weight generator
│   └── weights/                  — *.npy weight files (generated)
│       ├── embed_table.npy   [64,32]  INT4
│       ├── WQ/WK/WV/WO.npy  [32,32]  INT4
│       ├── W1.npy            [32,64]  INT4
│       ├── W2.npy            [64,32]  INT4
│       └── lm_head.npy       [32,64]  INT4
├── vivado/
│   └── create_block_design.tcl   — Vivado automation (PS + SmartConnect + M7 IP)
├── ip_repo/                      — M7 IP exported by Vitis HLS (generated)
├── scripts/
│   └── build_m8_vivado.sh        — full pipeline: HLS → IP → Vivado → bitstream
└── README.md                     — this file
```

---

## Milestone Summary

| Metric | Value |
|---|---|
| FPGA fabric | KR260 (`xck26-sfvc784-2LV-c`) |
| PL core | M7 `int4_sparse_attention` (INT4, W=8) |
| PL resources | 14 BRAM, 13 DSP, 10,206 LUT (8%), 136.99 MHz |
| FPGA attn latency | 10.5 μs/token (worst case, t≥7) |
| End-to-end (on board) | ~40–60 μs/token (incl. PS projections + FFN) |
| Model size | 12 KB (12,288 INT4 parameters) |
| Demo | Character-level LM, autoregressive, vocab=64 |
| Software fallback | Full numpy reference, verified matching HLS |
| Projected FPGA speedup | **17–18× vs CPU-only attention** |

---

## Next Steps (beyond M8)

1. **Real training** — fine-tune on a small corpus (Shakespeare, code snippets)
   using PyTorch + PTQ to produce meaningful INT4 weights
2. **Multi-layer** — add second transformer layer (another IP instance in BD)
3. **UART/display output** — show generated text directly on board terminal
4. **Power profiling** — INA260 power sweep over temperature/frequency
5. **hls4ml** — automate HLS generation from PyTorch model definition
