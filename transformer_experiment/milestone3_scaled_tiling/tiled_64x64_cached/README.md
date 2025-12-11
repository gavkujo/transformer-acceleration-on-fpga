# Tiled 64×64 Matrix Multiplication with Tile Caching

## Overview

This implementation **optimizes the tiled approach** by adding **tile caching** to eliminate redundant DRAM accesses.

### Problem Addressed

The uncached tiled implementation ([../tiled_64x64](../tiled_64x64/)) had **50% redundant memory traffic**:

```
Uncached approach:
  for ti in [0, 1]:
    for tj in [0, 1]:
      for tk in [0, 1]:
        load A[ti, tk] from DRAM  ← Loaded 2× per tile!
        load B[tk, tj] from DRAM  ← Loaded 2× per tile!
        compute C[ti, tj] += A × B

Example: A₀₀ loaded twice (for C₀₀ and C₀₁)
         B₀₀ loaded twice (for C₀₀ and C₁₀)

Result: 16 tile loads (8 A + 8 B)
        16,577 cycles in memory (98.2% of time)
```

### Solution: Pre-load & Cache

**Cache all tiles once, access from on-chip memory:**

```cpp
// Phase 1: Load all tiles into cache (once!)
mat_in_t A_cache[2][2][32][32];  // [ti][tk]
mat_in_t B_cache[2][2][32][32];  // [tk][tj]

for ti, tk: load A[ti, tk] → A_cache[ti][tk]   // 4 loads
for tk, tj: load B[tk, tj] → B_cache[tk][tj]   // 4 loads
                                                // Total: 8 loads ✓

// Phase 2: Compute from cache (zero DRAM reads!)
for ti in [0, 1]:
  for tj in [0, 1]:
    for tk in [0, 1]:
      compute C += A_cache[ti][tk] × B_cache[tk][tj]  ← Cache access!

Result: 8 tile loads (4 A + 4 B)
        50% memory reduction!
```

---

## Key Concepts

### What is Tile Caching?

**Tile caching** pre-loads all tiles into fast on-chip memory (BRAM/registers) before computation:

1. **Load phase**: Bulk load all tiles once
2. **Compute phase**: Access from cache with 1-cycle latency (not 100+ cycle DRAM latency)
3. **Store phase**: Write results back

**Benefits:**
- Eliminates redundant DRAM accesses
- Reduces memory bottleneck from 98% → ~80% of time
- Enables further optimizations (e.g., dataflow between phases)

### Memory Hierarchy

```
DRAM (slow, large)
  ↓ [load_tile]
Cache (fast, limited)
  ↓ [compute_tile]
Registers (fastest, tiny)
  ↓ [ALU operations]
Result
```

**Latency comparison:**
- DRAM: ~100 cycles per random access
- BRAM: 1-2 cycles
- Register: 0 cycles (combinational)

---

## Implementation Details

### Cache Data Structures

**A_cache indexed by [ti][tk]:**
- Stores A tiles for row tile index `ti` and reduction dimension `tk`
- Size: 2 × 2 × 32 × 32 × 1 byte = 4 KB
- Access pattern: Row-wise iteration (ti), reused across columns (tj)

**B_cache indexed by [tk][tj]:**
- Stores B tiles for reduction dimension `tk` and column tile index `tj`
- Size: 2 × 2 × 32 × 32 × 1 byte = 4 KB
- Access pattern: Column-wise iteration (tj), reused down rows (ti)

**Total cache size: 8 KB** (fits easily in BRAM: 630 KB available on KR260)

### Algorithm Flow

```
Phase 1: LOAD ALL TILES (4 + 4 = 8 tile loads)
  for ti = 0 to 1:
    for tk = 0 to 1:
      A_cache[ti][tk] ← load from A[ti*32:(ti+1)*32, tk*32:(tk+1)*32]
  
  for tk = 0 to 1:
    for tj = 0 to 1:
      B_cache[tk][tj] ← load from B[tk*32:(tk+1)*32, tj*32:(tj+1)*32]

Phase 2: COMPUTE FROM CACHE (8 tile computations)
  for ti = 0 to 1:
    for tj = 0 to 1:
      C_tile = 0
      for tk = 0 to 1:
        C_tile += A_cache[ti][tk] × B_cache[tk][tj]  ← Cache access!
      
      store C_tile → C[ti*32:(ti+1)*32, tj*32:(tj+1)*32]
```

**Key difference:** No `load_tile()` calls inside compute loops!

---

## Expected Performance

### vs Uncached Tiled 64×64

| Metric | Uncached | Cached (Expected) | Improvement |
|--------|----------|-------------------|-------------|
| **Load A tiles** | 8,288 cyc (8×) | 4,144 cyc (4×) | 2× faster |
| **Load B tiles** | 8,280 cyc (8×) | 4,140 cyc (4×) | 2× faster |
| **Compute** | 304 cyc | 304 cyc | Same |
| **Store** | 4,132 cyc | 4,132 cyc | Same |
| **Total** | **16,881 cyc** | **~8,600 cyc** | **~2× faster** |
| **Per-element** | 4.12 cyc/elem | **~2.1 cyc/elem** | **~2× better** |

**Memory time:** 98.2% → ~80% (still dominant, but reduced)

### vs Pipelined 32×32

| Metric | Pipelined 32×32 | Cached 64×64 (Expected) | Ratio |
|--------|-----------------|-------------------------|-------|
| Problem Size | 1,024 elements | 4,096 elements | 4× |
| Latency | 3,136 cyc | ~8,600 cyc | 2.7× slower |
| Per-element | 3.06 cyc/elem | ~2.1 cyc/elem | **1.5× faster!** |
| DSP | 512 | ~550 | Similar |

**Key insight:** Caching enables _better per-element efficiency_ than pipelined 32×32!

---

## Resource Analysis

### BRAM Usage Estimate

| Component | Size | Storage |
|-----------|------|---------|
| A_cache[2][2][32][32] | 4,096 bytes | BRAM |
| B_cache[2][2][32][32] | 4,096 bytes | BRAM |
| C_tile[32][32] | 4,096 bytes (INT32) | Registers (partitioned) |
| AXI buffers | ~1 KB | BRAM |
| **Total BRAM** | **~12 KB** | **4% of 630 KB** |

**Assessment:** Minimal BRAM impact, plenty of headroom.

### DSP Usage

Same as uncached version: **~550 DSPs (44% of 1,248)**
- Compute kernel: 544 DSPs (same pipelined core)
- Load/store addressing: 6 DSPs

---

## Building & Testing

### Build Commands

```bash
cd scripts/

# Full build (C sim + synthesis)
chmod +x build.sh
./build.sh

# Synthesis only
./build.sh -synth
```

### Expected Synthesis Results

Check: `proj_matmul_tiled_64x64_cached/solution1/syn/report/matmul_csynth.rpt`

**Validation targets:**
1. **Latency:** ~8,600 cycles (50% of uncached)
2. **Memory operations:** 8 loads (not 16!)
3. **BRAM:** ~12 KB usage
4. **DSP:** ~550 (maintained)
5. **Fmax:** ~137 MHz (maintained)

---

## Optimization Roadmap

### Current: Tile Caching ✓
- Eliminates 50% redundant loads
- Expected: ~2× speedup

### Next Step: Dataflow Between Phases

```cpp
#pragma HLS DATAFLOW
load_all_tiles();   // Phase 1
compute_all_tiles(); // Phase 2 (overlaps with Phase 1 tail)
store_all_tiles();   // Phase 3 (overlaps with Phase 2 tail)
```

**Expected:** Additional 10-15% improvement (hide load latency)

### Future: Double Buffering

```cpp
while (not_done) {
    load_buffer_A();       // Prefetch next tiles
    compute_buffer_B();    // Process current tiles
    swap_buffers();
}
```

**Expected:** Further 5-10% improvement

### Ultimate: Scale to 128×128

With caching, 128×128 becomes efficient:
- 4×4 tile grid = 16 tiles
- Each tile reused **4×** (not just 2×)
- Per-element: ~1.5 cyc/elem (better than pipelined 32×32!)

---

## Common Issues

### BRAM Overflow

**Symptom:** HLS fails with "unable to schedule operation ... on array"
- **Cause:** Cache arrays exceed BRAM capacity
- **Fix:** Reduce TILE_SIZE or use ARRAY_RESHAPE to store in URAM

### Incorrect Results

**Symptom:** Mismatch with golden reference
- **Cause:** Cache indexing error (ti/tk/tj confusion)
- **Fix:** Verify A_cache[ti][tk] and B_cache[tk][tj] indexing

### No Performance Gain

**Symptom:** Same latency as uncached version
- **Cause:** HLS allocated cache in DRAM (not BRAM)
- **Fix:** Add `#pragma HLS ARRAY_PARTITION` on cache arrays

---

## References

- **Previous:** [Uncached Tiled 64×64](../tiled_64x64/README.md)
- **Results Log:** [../../RESULTS_LOG.md](../../RESULTS_LOG.md)
- **Concept:** [Blocked Algorithms (Wikipedia)](https://en.wikipedia.org/wiki/Block_matrix)
