# Streaming MatMul Architecture Design

**Milestone**: Milestone 5: Streaming + Pipeline  
**Status**: 🔲 Planned (deferred from Milestone 2)  
**Priority**: Future optimization for production-scale inference  

---

## Motivation

Current tiling approach (Milestone 2-3) has proven scalability limits:

| Size | Cyc/Elem | Overhead | Status |
|------|----------|----------|--------|
| 32×32 | 3.06 | 0% | ✅ Optimal |
| 64×64 | 4.12 | +35% | ✅ Acceptable |
| 128×128 | 5.25 | +72% | ❌ Degrading |
| 256×256+ | Est. 6.5+ | >100% | ❌ Impractical |

**Root Cause:** Tiling overhead scales as O(n³/tile_size³):
- 64 tile operations × 1,077 cyc/op = 68,928 cycles overhead
- Only 2,432 cycles actual computation
- **28× more time managing tiles than computing**

**Conclusion:** For matrices 128×128+, streaming architecture required.

---

## Streaming Architecture Overview

### Core Concept: Systolic Array

Replace tile-based blocking with continuous element-wise dataflow:

```
┌─────────┐     ┌─────────┐     ┌─────────┐
│ Stream  │────▶│ Compute │────▶│ Stream  │
│  Input  │     │  Array  │     │  Output │
│ (AXI-S) │     │ (PE[N]) │     │ (AXI-S) │
└─────────┘     └─────────┘     └─────────┘
     ▲                                   
     │ No memory copies                  
     │ No tile orchestration             
     └─ Continuous data pumping          
```

### Key Differences from Tiling

| Aspect | Tiling (Current) | Streaming (Planned) |
|--------|------------------|---------------------|
| **Interface** | AXI Memory-Mapped | AXI Stream |
| **Data Movement** | Load → Compute → Store | Continuous Flow |
| **Parallelism** | Tile-level (coarse) | Element-level (fine) |
| **Control** | Triple-nested loops | Pipeline stages |
| **Memory** | Redundant tile loads | Each element once |
| **Scalability** | Degrades with size | Constant efficiency |

---

## Proposed Design

### 1. Processing Element (PE) Array

**Single PE:**
```cpp
void pe(
    hls::stream<int8_t> &a_in,     // Matrix A element
    hls::stream<int8_t> &b_in,     // Matrix B element
    hls::stream<int32_t> &partial, // Partial sum in
    hls::stream<int32_t> &result   // Partial sum out
) {
#pragma HLS PIPELINE II=1
#pragma HLS INTERFACE ap_ctrl_none port=return
    
    int8_t a = a_in.read();
    int8_t b = b_in.read();
    int32_t p = partial.read();
    
    result.write(p + a * b);
}
```

**2D PE Array (Systolic):**
- Arrange PEs in grid pattern
- Wave-front computation (diagonal propagation)
- Data reuse through nearest-neighbor communication
- No global memory access during compute

### 2. Stream Interface Design

**Input Streams:**
```cpp
hls::stream<int8_t> A_stream;     // Matrix A row-wise
hls::stream<int8_t> B_stream;     // Matrix B col-wise
```

**Output Stream:**
```cpp
hls::stream<int32_t> C_stream;    // Results as computed
```

**Control:**
```cpp
// Simple counter-based control
void matmul_stream(
    hls::stream<int8_t> &A,
    hls::stream<int8_t> &B,
    hls::stream<int32_t> &C,
    int N  // Matrix dimension
) {
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS DATAFLOW  // Fine-grain dataflow
    
    // Feed PEs continuously
    // No explicit load/store stages
}
```

### 3. Memory Access Pattern

**Current (Tiling):**
```
for each tile_op:
    Load A[ti][tk] (1,035 cyc)
    Load B[tk][tj] (1,035 cyc)
    Compute (38 cyc)
    Store C[ti][tj] (1,032 cyc)
Total: 3,140 cyc per tile_op
```

**Streaming:**
```
Continuous:
    A: 1 element/cycle → stream
    B: 1 element/cycle → stream
    Compute: II=1 pipeline
    C: 1 element/cycle ← stream
Total: N² cycles (optimal!)
```

---

## Expected Performance

### Theoretical Analysis

**32×32 Matrix:**
- Elements: 1,024
- Operations: 2 × 32³ = 65,536 ops
- **Streaming:** 1,024 cycles (1 cyc/elem) + pipeline fill
- **Current (pipelined):** 3,136 cycles (3.06 cyc/elem)
- **Speedup:** ~3× (eliminates memory overhead)

**128×128 Matrix:**
- Elements: 16,384
- Operations: 2 × 128³ = 4,194,304 ops
- **Streaming:** ~16,500 cycles (1.0 cyc/elem)
- **Current (tiled):** 86,057 cycles (5.25 cyc/elem)
- **Speedup:** 5.2× (removes tiling overhead)

**Scalability:**
- **Tiling:** Efficiency degrades ~23% per size doubling
- **Streaming:** Constant 1.0 cyc/elem regardless of size ✅

### Resource Estimates

**PE Array Configuration:**
```
Option 1: 16×16 PE array (256 PEs)
- DSP: 256 (20% of KR260)
- Throughput: 256 MACs/cycle
- Latency: N²/256 cycles

Option 2: 32×32 PE array (1,024 PEs)
- DSP: 1,024 (82% of KR260)
- Throughput: 1,024 MACs/cycle
- Latency: N²/1,024 cycles
```

**Tradeoff:** More PEs = lower latency but higher resource usage.

---

## Implementation Plan

### Phase 1: Single PE + Basic Streaming
1. Design single PE with streaming I/O
2. Implement simple 2×2 matmul as proof-of-concept
3. Verify streaming interface works
4. Measure II=1 achievable

### Phase 2: Linear PE Array (1D)
1. Extend to 1×N PE array (e.g., 32 PEs)
2. Implement partial sum propagation
3. Test with 32×32 matrix
4. Compare latency vs current pipelined

### Phase 3: 2D Systolic Array
1. Implement full N×N PE grid
2. Add diagonal wave-front control
3. Optimize data reuse patterns
4. Target 128×128 matrix

### Phase 4: Integration
1. Create AXI Stream adapters (memory → stream)
2. Add backpressure handling
3. Integrate with attention pipeline
4. End-to-end verification

---

## Challenges & Mitigations

### Challenge 1: Stream Synchronization
- **Problem:** AXI Streams require careful FIFO sizing
- **Solution:** Use `depth` pragma, monitor full/empty flags

### Challenge 2: Data Alignment
- **Problem:** Matrix elements arrive in different patterns (row-wise vs col-wise)
- **Solution:** Transpose buffer for B matrix, or skew array timing

### Challenge 3: Edge Cases
- **Problem:** Non-square matrices, remainder tiles
- **Solution:** Parameterize PE array, add boundary conditions

### Challenge 4: Verification Complexity
- **Problem:** Harder to debug streaming vs memory-mapped
- **Solution:** Start with small sizes, add waveform inspection

---

## Design Decisions

### Why Systolic Array?
- **Efficiency:** Maximum data reuse, minimal communication
- **Scalability:** Add PEs for throughput, maintain II=1
- **FPGA-friendly:** Local connections, no global routing congestion
- **Proven:** Used in TPUs, Google Edge TPU, Versal AI Engines

### Why AXI Stream?
- **Standard:** Compatible with DMA, video pipelines, Vitis Vision
- **Pipelining:** Natural fit for dataflow execution
- **Flexibility:** Easy to chain with softmax, LayerNorm, etc.
- **Low overhead:** No address generation, simple handshake

### Why Defer to Milestone 5?
- **Current needs:** Milestone 4 (attention) works fine with tiled 64×64
- **Complexity:** Streaming is major redesign (~2-3 days)
- **Dependencies:** Better to implement after attention prototype working
- **Learning curve:** Understand attention architecture first

---

## Success Criteria

**Minimum Viable Product:**
- ✅ 32×32 streaming matmul synthesizes
- ✅ Achieves II=1 throughout
- ✅ Latency < 1,100 cycles (better than current 3,136)
- ✅ C simulation matches PyTorch

**Production Ready:**
- ✅ 128×128+ scales with constant efficiency
- ✅ Latency ≤ 1.5 cyc/elem (vs 5.25 in tiling)
- ✅ Resource usage ≤ 50% DSP (leave room for multi-layer)
- ✅ Integrated with attention pipeline in Milestone 6

---

## References & Prior Art

**HLS Streaming Examples:**
- Xilinx UG902: "Using AXI4-Stream Interfaces"
- Vitis Libraries: Vision library uses streaming extensively
- Example: `hls::stream<>` with `#pragma HLS DATAFLOW`

**Systolic Array Papers:**
- Kung & Leiserson (1978): "Algorithms for VLSI Processor Arrays"
- Google TPU (2017): "In-Datacenter Performance Analysis"
- Xilinx Versal AI Engine: Built-in systolic array capabilities

**Similar Work:**
- FINN framework: Quantized NN streaming on FPGA
- HLS4ML: Particle physics streaming inference
- Vitis AI: DPU architecture (systolic-like)

---

**Next Steps When Ready:**
1. Review this design document
2. Prototype single PE in HLS
3. Benchmark against current tiling
4. Iterate based on results

**Dependencies:**
- Milestone 4 complete (attention working with tiled matmul)
- Understanding of attention pipeline dataflow
- FIFO/buffering strategy for KV cache

---

**Created**: February 22, 2026  
**Author**: GitHub Copilot (with Claude Sonnet 4.5)  
**Last Updated**: February 22, 2026
