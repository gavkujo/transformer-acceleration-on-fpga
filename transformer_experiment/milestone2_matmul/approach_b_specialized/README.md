# Approach B: Specialized Implementations

## Philosophy
**Build multiple optimized versions, each targeting a specific scenario.**

Instead of one "does-everything" design, we create a library of specialized kernels. Each is highly optimized for its specific use case.

## Why This Approach?

### Advantages ✅
1. **Easier to learn**: One optimization at a time
2. **Maximum performance**: Each can be hyper-optimized
3. **Easier to debug**: Smaller, focused implementations
4. **Design space exploration**: Compare different techniques
5. **Portfolio building**: Multiple projects to showcase

### Disadvantages ❌
1. **More code to maintain**: Separate implementations
2. **No runtime flexibility**: Must choose at deployment
3. **More synthesis time**: Build each version separately

## Implementation Roadmap

### 1. Baseline 16×16 ✅ CURRENT
**Focus**: Correctness and baseline metrics

**Characteristics**:
- No optimization pragmas
- Sequential execution
- Simple triple-nested loop
- Memory-mapped interfaces

**Purpose**:
- Verify algorithm works
- Establish reference performance
- Build test infrastructure

**Key Metrics**:
- Latency: ~4,000-6,000 cycles
- DSP Usage: 1-2
- Throughput: Very low

---

### 2. Pipelined 32×32 🔲 NEXT
**Focus**: Loop pipelining for throughput

**New Concepts**:
- `#pragma HLS PIPELINE II=1`
- Initiation Interval (II)
- Loop-carried dependencies
- Resource vs latency tradeoff

**Optimizations**:
```cpp
dot_loop: for (int k = 0; k < K; k++) {
    #pragma HLS PIPELINE II=1
    sum += A[i*K + k] * B[k*N + j];
}
```

**Expected Improvements**:
- Inner loop pipelined → new MAC every cycle
- Latency: Similar (~4K cycles)
- Throughput: Much higher
- DSP Usage: ~16-32 DSPs

**Challenges**:
- Memory bandwidth (need multiple reads per cycle)
- Array partitioning required
- Balancing II vs resources

---

### 3. Tiled 64×64 🔲 FUTURE
**Focus**: Memory hierarchy and scalability

**New Concepts**:
- Tiling/blocking algorithm
- BRAM management
- On-chip buffers
- Outer/inner loop structure

**Algorithm**:
```
For each tile_i in 0..(M/TILE_SIZE):
  For each tile_j in 0..(N/TILE_SIZE):
    Load tile of A into on-chip buffer
    Load tile of B into on-chip buffer
    Compute tile of C
    Write tile of C back to memory
```

**Key Decisions**:
- **Tile size**: 16×16 fits nicely in BRAM
- **Buffer sizing**: 3 tiles = 3×256 = 768 elements
- **Data reuse**: Maximize on-chip computation

**Expected Performance**:
- Handles any matrix size (up to DDR limits)
- Similar per-tile performance as pipelined
- Total latency scales with tiles
- Memory bandwidth becomes bottleneck

---

### 4. Streaming 128×128 🔲 FUTURE
**Focus**: AXI Stream and dataflow

**New Concepts**:
- AXI Stream interfaces (`hls::stream<>`)
- Producer-consumer patterns
- `#pragma HLS DATAFLOW`
- FIFO depth tuning

**Architecture**:
```
[Load A] → FIFO → [Compute] → FIFO → [Store C]
[Load B] ↗
```

**Three concurrent functions**:
1. `load_data()`: Stream A and B from DDR
2. `compute()`: Perform matmul on streams
3. `store_result()`: Stream C back to DDR

**Benefits**:
- Overlap load/compute/store
- Continuous operation
- Higher throughput
- Better DDR efficiency

**Challenges**:
- FIFO sizing (avoid deadlock/overflow)
- Synchronization between streams
- Handling matrix boundaries

---

## Comparison Matrix

| Version | Size | Main Feature | Latency | Throughput | DSPs | Complexity |
|---------|------|--------------|---------|------------|------|------------|
| Baseline | 16×16 | Correctness | 4-6K cycles | Very Low | 1-2 | ⭐ Simple |
| Pipelined | 32×32 | Loop pipeline | 4K cycles | Medium | 16-32 | ⭐⭐ Moderate |
| Tiled | 64×64 | Memory hier. | 20K+ cycles | Medium | 32-64 | ⭐⭐⭐ Complex |
| Streaming | 128×128 | Dataflow | 50K+ cycles | High | 64-128 | ⭐⭐⭐⭐ Advanced |

## Common Design Patterns

### Pattern 1: Triple Nested Loop
All implementations use this base structure:
```cpp
for i (rows of A):
  for j (cols of B):
    for k (dot product):
      accumulate
```

Different optimizations applied at different levels.

### Pattern 2: Interface Pragmas
All use memory-mapped interfaces:
```cpp
#pragma HLS INTERFACE m_axi port=A bundle=gmem0
#pragma HLS INTERFACE m_axi port=B bundle=gmem1
#pragma HLS INTERFACE m_axi port=C bundle=gmem2
#pragma HLS INTERFACE s_axilite port=return bundle=control
```

Streaming version will use `axis` instead of `m_axi`.

### Pattern 3: Data Type Promotion
All accumulate in INT32:
```cpp
int32_t sum = 0;
sum += (int32_t)A[...] * (int32_t)B[...];
```

Prevents overflow without needing to track bounds.

## Development Strategy

### Phase 1: Serial Implementation
Build each implementation one at a time:
1. ✅ Baseline first (done)
2. 🔲 Pipelined next
3. 🔲 Tiled third
4. 🔲 Streaming last

**Why serial?**: Each builds on lessons from previous.

### Phase 2: Comparison & Analysis
Once all are working:
1. Compare performance metrics
2. Analyze resource usage
3. Document tradeoffs
4. Choose best for transformer

### Phase 3: Integration
Select winner (or hybrid) for transformer implementation.

## How to Add New Implementation

### Step 1: Copy Template
```bash
cp -r baseline_16x16 my_new_version
cd my_new_version
```

### Step 2: Modify Source
- Update matrix dimensions in `matmul.h`
- Add optimization pragmas in `matmul.cpp`
- Update testbench for new size

### Step 3: Update Scripts
- Rename project in `build_matmul.tcl`
- Update test vector size

### Step 4: Test
```bash
cd ../../models/pytorch
python generate_test_vectors.py --size NEW_SIZE
cd ../approach_b_specialized/my_new_version/scripts
vitis_hls -f build_matmul.tcl
```

### Step 5: Document
- Create README.md explaining new optimizations
- Document performance improvements
- Note any challenges

## Success Criteria

### Functional
- ✅ C simulation passes
- ✅ Matches PyTorch golden reference
- ✅ Bit-exact results

### Performance
- 🎯 Latency meets target
- 🎯 Resource usage within bounds
- 🎯 Timing closure at 100MHz

### Quality
- 📝 Well documented
- 🧪 Comprehensive tests
- 📊 Performance characterized

---

## Next Steps

1. **Complete baseline**: Verify it works perfectly
2. **Start pipelined**: Learn pipelining concepts
3. **Measure improvement**: Compare against baseline
4. **Iterate**: Apply learnings to next version

Remember: **Measure everything!** The data drives optimization decisions.
