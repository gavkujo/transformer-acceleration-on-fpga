# Transformer on FPGA

Hardware transformer inference implementation targeting **AMD Xilinx Kria KR260**.  
All compute kernels in Vitis HLS 2024.2 — from raw matmul up to autoregressive KV-cache attention.

*(Also compatible with PYNQ-Z1 — see TCL scripts for part configuration)*

---

## Quick Start

```bash
# M4: 4-head multi-head attention (recommended)
cd milestone4_attention && bash scripts/build_multihead.sh -csim

# M5: AXI4-Stream + Dataflow
cd milestone5_streaming && bash scripts/build_streaming.sh -csim

# M6: KV cache autoregressive
cd milestone6_kvcache && bash scripts/build_kvcache.sh -csim

# M7: INT4 quantisation + block-sparse attention (W=8)
cd milestone7_optimization && bash scripts/build_int4.sh -csim

# M8: Character-LM demo (software mode, no board needed)
cd milestone8_deployment/host && python character_lm_demo.py
```

**Prerequisites:** Vitis HLS 2024.2, Python 3.10+, PyTorch (`pip install torch`)

---

## Results Summary

| Milestone | Description | Latency | BRAM | DSP | Max Error | Status |
|---|---|---|---|---|---|---|
| M1 | Environment (dummy adder) | — | — | — | — | ✅ |
| M2 | INT8 16×16 MatMul | 4,116 cycles | 0 | 8 | exact | ✅ |
| M3 | Tiled 64×64 MatMul | 16,881 cycles | 6 | 550 | exact | ✅ |
| M4a | Single-head attention 16×32 | 17,496 cycles | 11 | 15 | 2.01% | ✅ |
| M4b | Single-head attention 32×32 | 69,256 cycles | 13 | 15 | 3.02% | ✅ |
| M4c | **4-head attention 32×32** | **83,883 cycles** | **16** | **21** | **0.26%** | ✅ |
| M5 | AXI4-Stream + Dataflow | 85,862 / **83,809 interval** | 14 | 23 | 0.39% | ✅ |
| M6 | KV Cache autoregressive | **4,736 cycles/token** | 15 | 23 | 0.05% | ✅ |
| M7 | INT4 + block-sparse W=8 | **676–1,444 cycles/tok** | 14 | 13 | ~13% max rel† | ✅ |
| M8 | KR260 deploy + char-LM demo | **~10.5 μs/tok (FPGA)** | 14 | 13 | — | ✅ |

*† 13% max relative error only on near-zero outputs; max absolute error 0.23 — expected for INT4 quantisation.*

All synthesis: `xck26-sfvc784-2LV-c`, 10ns clock, **136.99–137.70 MHz Fmax**.

---

## Architecture Progression

```
M2/M3: Raw INT8 matrix multiply
         Q × Kᵀ  (building block)

M4:    Full multi-head attention
         softmax(Q × Kᵀ / √d) × V
         16→32 tokens, 1→4 heads
         Range-reduction exp softmax (0.26% error)

M5:    AXI4-Stream interfaces + DATAFLOW pragma
         read_qkv ──► process_heads ──► write_output  (overlapped pipeline)
         −59% FF, −49% LUT vs m_axi

M6:    Autoregressive KV cache
         One token per call, K/V appended to on-chip BRAM
         17.7× faster per generation step vs batch
         Causal mask: token t attends only 0..t

M7:    INT4 quantisation + block-sparse W=8  ✅
         qkv_t ap_int<4>, sliding window [t-W+1, t]
         −43% DSP, 2.8–3.3× faster/token vs M6

M8:    KR260 PS/PL deployment + character-LM demo  ✅
         PL: M7 IP via PYNQ (AXI-Lite + 6 m_axi DMA channels)
         PS: embed + QKV proj + FFN + LM head (numpy INT4)
         ~40–60 μs/tok end-to-end, 17× attn speedup vs ARM-only
         Demo: autoregressive character generation, vocab=64
```

---

## Milestones

### M1 — Environment Setup ✅
Verified Vitis HLS 2024.2 + KR260. Synthesised dummy adder.

### M2 — INT8 MatMul Primitive ✅

| Impl | Latency | cyc/elem | DSP |
|---|---|---|---|
| Baseline 16×16 | 4,116 | 16.1 | 8 |
| Pipelined 32×32 | 3,136 | 3.06 | 512 |

### M3 — Scaled Tiling ✅

| Size | Latency | cyc/elem | BRAM |
|---|---|---|---|
| 64×64 | 16,881 | 4.12 | 6 |
| 128×128 | 86,057 | 5.25 | 6 |

### M4 — Multi-Head Attention ✅

Key engineering decisions:
- **Widened fixed-point types** — `acc_t ap_fixed<32,18>`, `score_t ap_fixed<28,16>` to prevent INT8 dot-product overflow (max = 8 × 64² = 32,768)
- **Range-reduction exp** — `exp(x) = EXP_INT_LUT[⌊-x⌋] × Taylor₃(-frac(-x))` handles score gaps of 9000+ where Taylor₂ fails
- **Reciprocal LUT** — 256-entry table for fast softmax normalisation

| Config | Cycles | BRAM | DSP | Max Error |
|---|---|---|---|---|
| Single head 16×32 | 17,496 | 11 | 15 | 2.01% |
| Single head 32×32 | 69,256 | 13 | 15 | 3.02% |
| **4-head 32×32** | **83,883** | **16** | **21** | **0.26%** |

### M5 — AXI4-Stream + Dataflow ✅

Replaced m_axi ports with `hls::stream`. Added `#pragma HLS DATAFLOW` to overlap IO stages.

| Metric | M4 (m_axi) | M5 (stream) |
|---|---|---|
| Interval (throughput) | 83,884 cycles | **83,809 cycles** |
| FF | 7,195 | **2,934 (−59%)** |
| LUT | 8,892 | **4,520 (−49%)** |

### M6 — KV Cache Autoregressive Attention ✅

Token-by-token inference with causal attention and persistent on-chip K/V BRAM.

| Metric | Value |
|---|---|
| Accuracy | **0.05% max error, 0 mismatches** |
| Latency @ t=0 (1-token context) | 1,920 cycles |
| Latency @ t=31 (32-token context) | **4,736 cycles** |
| vs M4 batch full-context | **17.7× faster per step** |

See [milestone6_kvcache/README.md](milestone6_kvcache/README.md) for full details.

### M7 — INT4 + Block-Sparse Attention ✅

Two independent optimisations applied together:

1. **INT4 quantisation** (`ap_int<4>`, range [−8, 7]) — accumulator narrows from `ap_fixed<32,18>` → `ap_fixed<20,12>`, freeing DSPs
2. **Sliding-window sparse attention** (W=8) — token t attends only to last 8 cached tokens; O(W) instead of O(t)

| Metric | M6 (INT8 full) | M7 (INT4 sparse) | Saving |
|---|---|---|---|
| Latency (min) | 1,920 cycles | **676 cycles** | −65% |
| Latency (max) | 4,736 cycles | **1,444 cycles** | −70% |
| DSP | 23 | **13** | **−43%** |
| BRAM | 15 | **14** | −7% |
| LUT | 11,762 (10%) | **10,206 (8%)** | −13% |
| Max error | 0.05% | ~13% max rel* | quantisation tradeoff |

*Max relative error is on near-zero outputs only; absolute error < 0.23 everywhere.

### M8 — KR260 Deployment + Live Application ✅

Full PS/PL pipeline assembled and verified in software mode.

| Component | Location | Description |
|---|---|---|
| FPGA core | M7 `int4_sparse_attention` (10.5 μs/token) | PL via PYNQ |
| Embedding + QKV | `transformer.py` | PS ARM, numpy INT4 |
| FFN + decode | `transformer.py` | PS ARM, numpy |
| PYNQ driver | `transformer_driver.py` | AXI-Lite register map, DMA buffers |
| Block design | `vivado/create_block_design.tcl` | Zynq + SmartConnect + M7 |
| Demo | `character_lm_demo.py` | Autoregressive char-LM, vocab=64 |

```bash
# Runs without board (software mode):
python milestone8_deployment/host/character_lm_demo.py
```

See [milestone8_deployment/README.md](milestone8_deployment/README.md).

---

## Key Design Notes

### Softmax: Why Taylor₂ Broke and How We Fixed It
With INT8 inputs in [-64,63] and D_HEAD=8, raw scores reach ±5000. After max-subtraction, shifted values go to -9000. Taylor₂(x) gives large *positive* values for x ∈ (-10, -2) — e.g. Taylor₂(-5) = 8.5 vs real 0.007. The fix: range-reduction exp splits x = -(n+f), uses an 11-entry integer LUT and Taylor₃ on the fractional part only. Brought accuracy from 405% error → **0.26%**.

### Fixed-Point Overflow
First major bug in multi-head. INT8 dot products over D_HEAD=8 reach 32,768 — exceeds `ap_fixed<24,12>` range of ±2,048. Widened to `ap_fixed<32,18>` throughout.

---

## Project Structure

```
transformer_experiment/
├── README.md                          ← this file
├── milestone1_setup/                  ✅
├── milestone2_matmul/                 ✅  RESULTS_LOG.md
├── milestone3_scaled_tiling/          ✅  README.md
├── milestone4_attention/              ✅  SEQUENCE_MULTIHEAD_RESULTS.md
│   ├── hls/src/  attention.cpp, multihead_attention.cpp
│   ├── models/   test_vectors_multihead/
│   └── scripts/  build_multihead.sh
├── milestone5_streaming/              ✅
│   ├── hls/src/  streaming_attention.cpp
│   └── scripts/  build_streaming.sh
├── milestone6_kvcache/                ✅  README.md
│   ├── hls/src/  kv_cache_attention.cpp
│   └── scripts/  build_kvcache.sh
├── milestone7_optimization/           ✅  README.md
│   ├── hls/src/  int4_sparse_attention.cpp
│   └── scripts/  build_int4.sh
├── milestone8_deployment/             ✅  README.md
    ├── host/  transformer_driver.py, transformer.py, character_lm_demo.py
    ├── models/ initialize_weights.py, weights/*.npy
    └── vivado/ create_block_design.tcl
```

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Vitis HLS UG1399](https://docs.amd.com/r/en-US/ug1399-vitis-hls)
- [Task Roadmap](../ideation/task.txt)

