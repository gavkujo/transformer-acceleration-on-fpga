# HLS Optimization Concepts for Matrix Multiplication

Deep dive into HLS techniques used across our matmul implementations.

## Table of Contents
1. [Loop Pipelining](#loop-pipelining)
2. [Loop Unrolling](#loop-unrolling)
3. [Array Partitioning](#array-partitioning)
4. [Dataflow](#dataflow)
5. [Memory Interfaces](#memory-interfaces)
6. [Tiling Strategy](#tiling-strategy)

---

## Loop Pipelining

### Concept
Execute multiple loop iterations concurrently by overlapping them.

### Without Pipelining (Sequential)
```
Iteration: |--1--|  |--2--|  |--3--|  |--4--|
Time:      0     1  2     3  4     5  6     7
```
Each iteration waits for previous to complete.

### With Pipelining (II=1)
```
Iteration: |--1--|
                |--2--|
                     |--3--|
                          |--4--|
Time:      0     1     2     3     4     5     6
```
New iteration starts every cycle (II=1).

### HLS Pragma
```cpp
for (int i = 0; i < N; i++) {
    #pragma HLS PIPELINE II=1
    c[i] = a[i] + b[i];
}
```

### Initiation Interval (II)
**Definition**: Cycles between starting successive loop iterations.

- **II=1**: Best case - new iteration every cycle
- **II=2**: New iteration every 2 cycles
- **II=N**: Some dependency preventing overlap

### What Limits II?

#### 1. **Data Dependencies**
```cpp
for (int i = 1; i < N; i++) {
    a[i] = a[i-1] + b[i];  // ❌ Depends on previous a[i-1]
}
```
Cannot pipeline well due to loop-carried dependency.

#### 2. **Memory Ports**
```cpp
for (int i = 0; i < N; i++) {
    #pragma HLS PIPELINE II=1
    sum += array[i] + array[i+1];  // ❌ Needs 2 reads per cycle
}
```
Single-port array can't provide 2 values simultaneously.

**Solution**: Array partitioning.

#### 3. **Resource Limitations**
If II=1 requires 100 DSPs but chip has 50, HLS increases II.

---

## Loop Unrolling

### Concept
Replicate loop body to execute multiple iterations in parallel.

### Example
**Original**:
```cpp
for (int i = 0; i < 8; i++) {
    c[i] = a[i] * b[i];
}
```

**Unrolled by 4**:
```cpp
// Iteration 0:
c[0] = a[0] * b[0];
c[1] = a[1] * b[1];
c[2] = a[2] * b[2];
c[3] = a[3] * b[3];
// Iteration 1:
c[4] = a[4] * b[4];
c[5] = a[5] * b[5];
c[6] = a[6] * b[6];
c[7] = a[7] * b[7];
```

### HLS Pragma
```cpp
#pragma HLS UNROLL factor=4
```

Options:
- `factor=N`: Unroll by factor of N
- No factor: Complete unroll
- `skip_exit_check`: Optimize loop exit handling

### Resource Impact
**Unroll factor 4**:
- Uses 4× multipliers (4 DSPs)
- Reads 4 array elements per cycle
- Reduces iterations by 4×
- Increases latency per iteration slightly

### When to Unroll?

**✅ Good for:**
- Small, fixed-size loops
- Plenty of available resources
- Memory bandwidth available
- Independent iterations

**❌ Bad for:**
- Large loops (explosion in logic)
- Limited resources
- Memory port constraints

---

## Array Partitioning

### Problem
BRAM has limited ports (typically 2: 1 read + 1 write, or 2 read/write).

Pipelined/unrolled loops need multiple accesses per cycle:
```cpp
#pragma HLS PIPELINE II=1
for (int k = 0; k < K; k++) {
    sum += A[i*K + k] * B[k*N + j];  // 2 reads per cycle
}
```

### Solution Types

#### 1. **Complete Partitioning**
```cpp
#pragma HLS ARRAY_PARTITION variable=A complete
```
- Splits array into individual registers/LUTs
- All elements accessible simultaneously
- **Use for**: Small arrays (< 1KB)

#### 2. **Cyclic Partitioning**
```cpp
#pragma HLS ARRAY_PARTITION variable=A cyclic factor=4
```
- Elements 0,4,8,... → Bank 0
- Elements 1,5,9,... → Bank 1
- Elements 2,6,10,... → Bank 2
- Elements 3,7,11,... → Bank 3

**Use for**: Strided access patterns.

#### 3. **Block Partitioning**
```cpp
#pragma HLS ARRAY_PARTITION variable=A block factor=4
```
- Elements 0-N/4 → Bank 0
- Elements N/4-N/2 → Bank 1
- etc.

**Use for**: Contiguous access patterns.

### Example: MatMul
```cpp
int8_t A[M*K];
int8_t B[K*N];
#pragma HLS ARRAY_PARTITION variable=A cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=B cyclic factor=16

for (int k = 0; k < K; k++) {
    #pragma HLS PIPELINE II=1
    #pragma HLS UNROLL factor=16
    // Can now read 16 elements from A and B per cycle
}
```

---

## Dataflow

### Concept
Pipeline function calls by allowing them to execute concurrently.

### Without Dataflow
```
Function:  [load_A] → [load_B] → [compute] → [store_C]
Time:      0------5   6------11  12-----20   21----25
```
Sequential execution.

### With Dataflow
```cpp
void top() {
    #pragma HLS DATAFLOW
    load_A();
    load_B();
    compute();
    store_C();
}
```

```
Function:  [load_A]
           [load_B]
                [compute]
                       [store_C]
Time:      0----5----10----15----20----25
```
Functions overlap, connected by FIFOs.

### Requirements

#### 1. **Producer-Consumer Pattern**
```cpp
void producer(hls::stream<int>& out) {
    for (int i = 0; i < N; i++)
        out.write(data[i]);
}

void consumer(hls::stream<int>& in) {
    for (int i = 0; i < N; i++)
        result[i] = process(in.read());
}
```

#### 2. **No Feedback Loops**
❌ **Invalid**:
```cpp
void top() {
    #pragma HLS DATAFLOW
    func1(x);  // Writes to x
    func2(x);  // Reads from x
    func1(x);  // Writes to x again - creates cycle!
}
```

#### 3. **Balanced Rates**
Producer and consumer should have similar throughput.

### FIFO Sizing
```cpp
#pragma HLS STREAM variable=fifo depth=32
```
- Too small: Stalls, poor performance
- Too large: Wastes BRAM
- Rule of thumb: 2-4× latency difference

---

## Memory Interfaces

### m_axi (AXI Master)
For accessing large off-chip memory (DDR):
```cpp
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=256
```

**Parameters**:
- `port`: Which function argument
- `offset=slave`: Address from CPU
- `bundle`: Group related accesses
- `depth`: Hint for buffer sizing

**Use for**: Large matrices that don't fit on-chip.

### s_axilite (AXI-Lite Slave)
For CPU control and small config data:
```cpp
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INTERFACE s_axilite port=config bundle=control
```

**Use for**: Start/stop signals, scalar parameters.

### axis (AXI Stream)
For streaming data:
```cpp
void func(hls::stream<int>& in, hls::stream<int>& out) {
    #pragma HLS INTERFACE axis port=in
    #pragma HLS INTERFACE axis port=out
    
    int val = in.read();
    out.write(val * 2);
}
```

**Use for**: Continuous data flow, pipelined systems.

### bram (Block RAM)
For on-chip memory:
```cpp
#pragma HLS INTERFACE bram port=scratch
```

**Use for**: Intermediate buffers, local storage.

---

## Tiling Strategy

### Why Tile?
Large matrices don't fit in on-chip memory:
- 64×64 INT8 matrix = 4KB
- 128×128 INT8 matrix = 16KB
- 256×256 INT8 matrix = 64KB

KR260 has ~630KB BRAM total, but transformers need:
- 3 matrices (A, B, C) simultaneously
- Plus intermediate buffers
- Plus KV cache for attention

### Algorithm

```
C[M×N] = A[M×K] × B[K×N]

Tile size: T×T (e.g., 16×16)

for (int i = 0; i < M; i += T):
  for (int j = 0; j < N; j += T):
    for (int k = 0; k < K; k += T):
      // Load tiles into on-chip buffers
      load_tile_A[T×T] from A[i:i+T, k:k+T]
      load_tile_B[T×T] from B[k:k+T, j:j+T]
      
      // Compute on-chip
      matmul_tile(tile_A, tile_B, tile_C)
      
      // Accumulate to C (multiple k tiles contribute)
      accumulate_tile_C to C[i:i+T, j:j+T]
```

### Tile Size Selection

**Considerations**:
1. **BRAM capacity**: 3 tiles must fit
2. **Computation**: Larger tiles = fewer loads
3. **DSP utilization**: Keep DSPs busy

**Example**:
- Tile size 16×16 INT8 = 256 bytes
- 3 tiles = 768 bytes (fits easily)
- Each tile: 256 MACs
- Good balance

### Data Reuse
Outer product formulation maximizes reuse:
```
for each row i of tile_A:
  for each col j of tile_B:
    for each element k:
      C[i,j] += A[i,k] * B[k,j]
```

- Each element of A used N times
- Each element of B used M times
- Minimizes memory bandwidth

---

## Putting It All Together

### Baseline 16×16
```cpp
// No pragmas - just correctness
for i:
  for j:
    for k:
      sum += A[i,k] * B[k,j]
```

### Pipelined 32×32
```cpp
for i:
  for j:
    #pragma HLS PIPELINE II=1  // ← Key addition
    for k:
      sum += A[i,k] * B[k,j]

#pragma HLS ARRAY_PARTITION variable=A cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=B cyclic factor=16
```

### Tiled 64×64
```cpp
for i (tiles):
  for j (tiles):
    load_tile(A)   // → On-chip buffer
    load_tile(B)   // → On-chip buffer
    
    compute_tile:  // Pipelined inner matmul
      for ii:
        for jj:
          #pragma HLS PIPELINE II=1
          for kk:
            ...
```

### Streaming 128×128
```cpp
void top() {
    #pragma HLS DATAFLOW
    load_data(A_stream, B_stream);
    compute(A_stream, B_stream, C_stream);
    store_data(C_stream);
}
```

---

## Key Takeaways

1. **Start simple**: Baseline first, optimize later
2. **Measure everything**: Profile before optimizing
3. **One pragma at a time**: Understand each impact
4. **Balance resources**: Don't over-optimize one aspect
5. **Memory is crucial**: Bandwidth often limits performance
6. **Test constantly**: Verify correctness after each change

## References
- [UG1399 - Vitis HLS User Guide](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls)
- [Optimization Methodology](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/Optimization-Methodology)
- [Pragma Reference](https://docs.xilinx.com/r/en-US/ug1399-vitis-hls/HLS-Pragmas)
