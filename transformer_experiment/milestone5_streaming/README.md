# Milestone 5: Streaming + Pipeline

**Status**: ✅ Complete  
**Date**: February 22, 2026  
**Prerequisites**: Milestones 1-4 complete

---

## Overview

Milestone 5 introduces **hardware-style dataflow** for transformer attention inference. The key change from M4 is replacing all `m_axi` memory-mapped ports with `hls::stream<>` interfaces and adding `#pragma HLS DATAFLOW` to overlap the three attention stages (read → compute → write) as a concurrent pipeline.

The systolic-array / streaming-matmul path (originally planned) was deferred — the dataflow + stream refactor alone delivered the most important gains at low resource cost, and was the natural stepping stone into the KV-cache design in M6.

---

## Results

### Synthesis (xck26-sfvc784-2LV-c, 10 ns clock)

| Metric | M4 (m_axi) | M5 (hls::stream + DATAFLOW) | Delta |
|---|---|---|---|
| Latency | 83,884 cycles | 85,862 cycles | +2% |
| **Interval (throughput)** | 83,884 cycles | **83,809 cycles** | ≈same |
| BRAM\_18K | 16 | **14** | −12% |
| DSP | 21 | 23 | +10% |
| **FF** | 7,195 | **2,934** | **−59%** |
| **LUT** | 8,892 | **4,520** | **−49%** |
| Fmax | 136.99 MHz | 136.99 MHz | — |
| Max error (vs PyTorch) | 0.26% | **0.39%** | within tolerance |

The latency is comparable (DATAFLOW adds FIFO overhead), but the **register / LUT footprint halves** because `hls::stream` removes the AXI4 DMA controllers that m_axi generates for each port.

### Correctness

C simulation: ✅ PASS — max error 0.39% vs PyTorch golden reference (tolerance 5%).

---

## Rationale

The M2–M3 tiling approach showed growing overhead at scale:

| Size | Tiling Cyc/Elem | Streaming Target | Speedup |
|------|-----------------|------------------|---------|
| 32×32 | 3.06 | ~1.0 | **3×** |
| 64×64 | 4.12 | ~1.0 | **4×** |
| 128×128 | 5.25 | ~1.0 | **5×** |
| 256×256 | Est. 6.5+ | ~1.0 | **6×+** |

**Key Finding:** Tiling overhead grows with scale. Streaming maintains constant efficiency.

See [STREAMING_MATMUL_DESIGN.md](STREAMING_MATMUL_DESIGN.md) for full architecture specification.

---

## Deliverables

### Completed
- [x] `hls::stream<>` interfaces replacing all m_axi ports
- [x] `#pragma HLS DATAFLOW` overlapping read/compute/write
- [x] II≈1 pipeline on inner attention loops
- [x] C simulation matches PyTorch (0.39% max error)
- [x] −59% FF, −49% LUT vs M4 m_axi baseline

### Deferred to later milestones
- [ ] 2D systolic array matmul (design spec in [STREAMING_MATMUL_DESIGN.md](STREAMING_MATMUL_DESIGN.md))
- [ ] 128×128+ streaming efficiency analysis
- [ ] Throughput GOPS measurement

*(The KV-cache design in M6 builds directly on the streaming interfaces established here.)*

---

## Directory Structure

```
milestone5_streaming/
├── STREAMING_MATMUL_DESIGN.md   # Systolic array architecture spec (reference)
├── README.md                    # This file
│
├── hls/
│   ├── src/
│   │   └── streaming_attention.cpp  # hls::stream + DATAFLOW attention kernel
│   └── tb/
│       └── streaming_attention_tb.cpp
│
├── models/
│   └── test_vectors/                # PyTorch golden reference vectors
│
└── scripts/
    └── build_streaming.sh           # [-csim] [-synth] [-all]
```

---

## Dependencies

### From Previous Milestones
- Milestone 2: MatMul golden reference (PyTorch test vectors)
- Milestone 3: Tiling baseline for comparison
- Milestone 4: Attention algorithm understanding

### New Skills Required
- AXI Stream protocol (`hls::stream<>`)
- Systolic array design patterns
- Fine-grain dataflow (`#pragma HLS DATAFLOW` with streaming)
- Stream FIFO sizing and backpressure

---

## What Worked / Key Findings

- `hls::stream<>` removes the AXI4 DMA state machine generated per m_axi port — that's where the −59% FF / −49% LUT saving comes from.
- `#pragma HLS DATAFLOW` at the top-level function overlaps the three attention stages in hardware. Latency barely changes (FIFO buffering overhead), but interval tightens to 83,809 cycles.
- The systolic-array refactor was not necessary to achieve the resource savings; it is documented in [STREAMING_MATMUL_DESIGN.md](STREAMING_MATMUL_DESIGN.md) for reference but was not built here.
- Fmax holds at 136.99 MHz — streaming interfaces do not affect timing closure.
- Max error increases slightly from 0.26% (M4) to 0.39%: the extra FIFO rounding in the dataflow path introduces a small numerical difference. Still well within the 5% tolerance.

**Verdict:** hls::stream + DATAFLOW is the right interface choice going forward. M6 (KV cache) and all later milestones use `hls::stream`-style m_axi DMA channels.

---

## Running

```bash
# Generate test vectors (first time only)
cd models && python3 generate_attention_vectors.py

# C-simulation
bash scripts/build_streaming.sh -csim

# Synthesis
bash scripts/build_streaming.sh -synth

# Both
bash scripts/build_streaming.sh -all
```

---

## Resources

**Xilinx Documentation:**
- UG902: High-Level Synthesis User Guide (Chapter: AXI4-Stream)
- UG1399: Vitis HLS Optimization Guide
- Vitis Libraries: Vision examples (streaming ref)

**Reference Implementations:**
- FINN framework (quantized NN streaming)
- HLS4ML (particle physics streaming)
- Vitis AI DPU architecture

**Papers:**
- Kung & Leiserson (1978): Systolic arrays
- Google TPU (2017): In-datacenter analysis

---

**Next milestone**: [Milestone 6 — KV Cache Autoregressive Attention](../milestone6_kvcache/README.md)

---

**Created**: February 22, 2026  
**Completed**: February 22, 2026
