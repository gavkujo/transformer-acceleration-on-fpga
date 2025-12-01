# Transformer on FPGA - Development Log

## Overview
Implementing transformer model inference on AMD Xilinx Kria KV260/KR260 using Vitis HLS.

**Target Board:** AMD Xilinx Kria KV260/KR260 (xck26-sfvc784-2LV-c)

**Alternative Board:** PYNQ-Z1 (xc7z020clg400-1) - Update part in TCL scripts

---

## Milestone 1: Environment Setup ✅

**Date:** February 21, 2026  
**Status:** ✅ COMPLETE

### Objective
Verify Vitis HLS toolchain works correctly with KR260 board support.

### Deliverables
- [x] Simple adder implementation
- [x] Testbench with multiple test cases
- [x] TCL build script
- [x] Documentation
- [x] Successful synthesis on KR260 target

### Files Created
- `milestone1_setup/hls/adder/src/adder.{cpp,h}`
- `milestone1_setup/hls/adder/tb/adder_tb.cpp`
- `milestone1_setup/scripts/build_adder.tcl`
- `milestone1_setup/README.md`

### Results
**C Simulation:** ✅ All 4 tests passed  
**C Synthesis:** ✅ Successful  

**Performance:**
- Latency: 0 cycles (combinational)
- Estimated Fmax: 331.56 MHz (3.3x target of 100 MHz)
- Timing: 3.016 ns

**Resource Usage:**
- BRAM: 0/288 (0%)
- DSP: 0/1248 (0%)
- FF: 150/234,240 (~0%)
- LUT: 271/117,120 (~0%)

### Key Learnings
- Vitis HLS 2024.2 works perfectly with KR260 (xck26-sfvc784-2LV-c)
- AXI-Lite interfaces synthesize cleanly
- Simple operations have massive timing headroom
- KR260 has plenty of resources for complex designs

---

## Milestone 2: INT8 MatMul ✅ Structure Ready

**Date Started:** February 21, 2026  
**Status:** Baseline implementation complete, ready for testing

### Objective
Implement deterministic 16×16 INT8 matrix multiplication with multiple optimization strategies.

### Approach
Building **two parallel approaches**:
- **Approach A (Flexible)**: One parameterized design (future)
- **Approach B (Specialized)**: Multiple optimized versions (current focus)

### Deliverables - Baseline 16×16

#### Implementation ✅
- [x] Triple-nested loop matmul (M=16, K=16, N=16)
- [x] INT8 input, INT32 output (prevent overflow)
- [x] Memory-mapped AXI interfaces
- [x] No optimization pragmas (baseline reference)

#### Testing ✅
- [x] C++ testbench with file I/O
- [x] PyTorch golden reference generator
- [x] Simple pattern test
- [x] Random value test with verification

#### Documentation ✅
- [x] Comprehensive READMEs
- [x] HLS concepts guide
- [x] Approach comparison framework
- [x] Step-by-step build instructions

### Files Created
```
milestone2_matmul/
├── README.md
├── docs/
│   └── hls_concepts.md
├── models/pytorch/
│   └── generate_test_vectors.py
└── approach_b_specialized/
    ├── README.md
    └── baseline_16x16/
        ├── README.md
        ├── hls/src/matmul.{cpp,h}
        ├── hls/tb/matmul_tb.cpp
        └── scripts/build_matmul.tcl
```

### Next Steps
1. Generate test vectors: `python generate_test_vectors.py --size 16`
2. Build baseline: `vitis_hls -f build_matmul.tcl`
3. Analyze synthesis results
4. Proceed to pipelined 32×32 implementation

### Key Learnings
- TBD after first synthesis run

### Performance Metrics
- TBD after synthesis

---

## Milestone 3: Scaled MatMul + Tiling (Planned)

**Status:** NOT STARTED

---

## Milestone 4: Single Attention Head (Planned)

**Status:** NOT STARTED

---

## Development Notes

### Environment
- OS: Linux
- Workspace: `/home/mlda/Desktop/Garv/transformer_experiment/`
- HLS Tool: Vitis HLS (version TBD)

### Resources
- [AMD Vitis HLS User Guide](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls)
- [KV260 Documentation](https://www.xilinx.com/products/som/kria/kv260-vision-starter-kit.html)
