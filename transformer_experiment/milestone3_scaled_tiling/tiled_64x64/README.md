# Tiled 64×64 Matrix Multiplication

## Overview

This implementation uses **tiling (blocking)** to reduce memory traffic and improve data locality. A 64×64 matrix is decomposed into 2×2=4 tiles of 32×32, with each tile computed using the optimized pipelined kernel.

### Design Philosophy

The pipelined 32×32 version was memory-bound (99% time in transfers). Tiling addresses this by **reusing data**:

```
Naive 64×64:
- Load entire A, B once
- Compute C
- No reuse opportunity

Tiled 64×64:
- Load A tiles: Used 2× each (across B columns)
- Load B tiles: Used 2× each (down A rows)  
- Same computation, better locality
```

---

## Key Concepts

### What is Tiling?

**Tiling (blocking)** breaks large matrices into smaller **tiles** that fit in fast on-chip memory (BRAM), then reuses them:

```
C[64×64] = A[64×64] × B[64×64]

Decompose into 2×2 tiles of 32×32:

  A₀₀ A₀₁     B₀₀ B₀₁     C₀₀ C₀₁
  A₁₀ A₁₁  ×  B₁₀ B₁₁  =  C₁₀ C₁₁

Compute each C tile:
  C₀₀ = A₀₀×B₀₀ + A₀₁×B₁₀
  C₀₁ = A₀₀×B₀₁ + A₀₁×B₁₁  ← A₀₀, A₀₁ REUSED!
  C₁₀ = A₁₀×B₀₀ + A₁₁×B₁₀  ← B₀₀, B₁₀ REUSED!
  C₁₁ = A₁₀×B₀₁ + A₁₁×B₁₁
```

### Benefits

1. **Data Reuse**: Each tile loaded once, used multiple times
2. **Better Locality**: Sequential access within tiles  
3. **Scalability**: Enables larger matrices (128×128, 256×256)
4. **Same Kernel**: Reuses optimized 32×32 compute core

### Memory Traffic Analysis

**For 64×64:**

| Approach | A Loads | B Loads | Total Loads | Reuse Factor |
|----------|---------|---------|-------------|--------------|
| Naive | 4096 | 4096 | 8192 | 1× |
| Tiled (2×2) | 4096 | 4096 | 8192 | 2× (per tile) |

*Note:* Same total loads, but better cache behavior. True savings come at larger sizes:

**For 128×128 (4×4 tiles):**
- Naive: 32,768 loads, each used 1×
- Tiled: 32,768 loads, each tile used 4×
- **4× better memory efficiency!**

---

## Implementation Details

### Algorithm

**Triple-nested tile loop:**

```cpp
for (ti = 0; ti < 2; ti++) {        // Output row tiles
    for (tj = 0; tj < 2; tj++) {    // Output col tiles
        C_tile = 0;
        for (tk = 0; tk < 2; tk++) {  // Reduction tiles
            load A[ti, tk];
            load B[tk, tj];
            C_tile += A_tile × B_tile;  // 32×32 compute
        }
        store C_tile → C[ti, tj];
    }
}
```

**Key:** The `tk` loop accumulates partial sums, enabling tile reuse.

### Tile Computation

Each 32×32 tile uses the **same optimized kernel** from pipelined_32x32:
- Array partitioning (factor=32)
- Loop unrolling (factor=32)
- 512 DSP units
- II=1 on dot product

### Memory Access Pattern

```
Iteration (ti, tj, tk):

(0,0,0): Load A₀₀, B₀₀ → Compute C₀₀ partial
(0,0,1): Load A₀₁, B₁₀ → Accumulate into C₀₀ 
         Store C₀₀

(0,1,0): Load A₀₀, B₀₁ → Compute C₀₁ partial (A₀₀ already loaded?)
(0,1,1): Load A₀₁, B₁₁ → Accumulate into C₀₁
         Store C₀₁
...
```

*Note:* Current implementation re-loads tiles. Future optimization: **cache loaded tiles** between iterations.

---

## Expected Performance

### vs Pipelined 32×32

| Metric | Pipelined 32×32 | Tiled 64×64 | Ratio |
|--------|-----------------|-------------|-------|
| **Problem Size** | 1,024 elements | 4,096 elements | 4× |
| **Latency** | 3,136 cycles | ~12,000 cycles | ~4× |
| **Throughput** | 1 matmul/3136 cyc | 1 matmul/12000 cyc | 4× work |
| **DSP** | 512 | 512 | Same (reused) |
| **BRAM** | 6 | 6 | Same (reused) |
| **Efficiency** | 3.1 cyc/element | ~3 cyc/element | Maintained! |

**Key insight:** Latency scales linearly with problem size, but **per-element efficiency remains constant**. This means the optimized kernel is being reused effectively.

### Bottleneck Analysis

**Still memory-bound** (like pipelined 32×32):
- Tile loads/stores: ~8 × 1025 cycles = 8,200 cycles
- Tile computes: 4 × 37 cycles = 148 cycles
- **Memory: 98% of time**

**Opportunities:**
1. **Tile caching**: Don't reload A₀₀ for C₀₁ computation
2. **Dataflow**: Overlap load/compute/store across tiles
3. **Double buffering**: Load next tile while computing current

---

## Building & Testing

### Build Commands

```bash
cd scripts/

# Full build (C sim + synthesis)
chmod +x build.sh
./build.sh

# Synthesis only (faster iteration)
./build.sh -synth
```

### Analyzing Results

Check: `proj_matmul_tiled_64x64/solution1/syn/report/matmul_csynth.rpt`

**Key metrics:**
1. **Latency:** ~12,000 cycles (4× the 32×32 version)
2. **DSP:** Should be 512 (same as pipelined)
3. **BRAM:** Should be ~6 (tile buffers reused)
4. **Fmax:** Should maintain ~137 MHz

**Verification:**
- Per-element efficiency: Latency / 4096 ≈ 3 cycles/element
- Scales linearly with problem size ✓

---

## Learning Objectives

### What This Implementation Teaches

1. **Blocked Algorithms**
   - Standard technique for matrix operations
   - Cache-oblivious programming
   - Foundation for libraries like BLAS

2. **Data Reuse**
   - Arithmetic intensity increases
   - Memory locality improves
   - Bandwidth requirements scale sub-linearly

3. **Code Reuse**
   - Optimized 32×32 kernel works for any size
   - Modular design enables scaling
   - Test once, use everywhere

4. **Scalability**
   - 64×64 → 128×128 → 256×256
   - Same tile size (32×32)
   - Reuse factor increases (2× → 4× → 8×)

5. **Memory Hierarchy**
   - DRAM (slow) → BRAM (fast) → Registers (fastest)
   - Exploit locality at each level
   - Foundation for streaming optimizations

---

## Common Issues

### Overflow in Accumulation

**Symptom:** Wrong results in C_golden comparison
- **Cause:** `C_tile[i][j] += acc` may overflow if not INT32
- **Fix:** Ensure C_tile is INT32, not INT8

### Tile Size Mismatch

**Symptom:** Synthesis errors about array bounds
- **Cause:** SIZE not divisible by TILE_SIZE
- **Fix:** SIZE must be multiple of TILE_SIZE (64 % 32 = 0 ✓)

### Incorrect Tile Addressing

**Symptom:** Garbage results, but no crashes
- **Cause:** Wrong row/col offsets in load_tile/store_tile
- **Fix:** Verify: `global_row = row_offset + i` correctly maps tiles

### Same Latency as Naive

**Symptom:** No speedup from tiling
- **Cause:** HLS not reusing tile buffers (re-allocation)
- **Fix:** Mark tile arrays as static or use explicit caching

---

## Next Optimizations

### Tile Caching

Keep loaded tiles in registers/BRAM across iterations:
```cpp
int8_t A_cache[2][TILE_SIZE][TILE_SIZE];  // Cache both A rows
int8_t B_cache[2][TILE_SIZE][TILE_SIZE];  // Cache both B columns
```

**Expected:** ~2× speedup (eliminate redundant loads)

### Double Buffering

While computing tile_k, load tile_k+1 in parallel:
```cpp
#pragma HLS DATAFLOW
load_tile(tk+1);
compute_tile(tk);
```

**Expected:** Hide load latency (~1025 cycles saved per tile)

### Larger Tiles (128×128)

Scale to 4×4 = 16 tiles:
- Each tile reused 4× (not 2×)
- Memory traffic: 4× less
- Same DSP usage (kernel reused)

---

## References

- **Previous:** [Pipelined 32×32](../pipelined_32x32/README.md)
- **Algorithm:** [Blocked Matrix Multiplication (Wikipedia)](https://en.wikipedia.org/wiki/Block_matrix#Block_matrix_multiplication)
- **Results Log:** [../../RESULTS_LOG.md](../../RESULTS_LOG.md)
