#include "matmul.h"

/*
 * Pipelined 32×32 INT8 Matrix Multiplication
 * -----------------------------------------
 * Design Goals:
 * 1. Explicit pipelining to achieve II≈1 (vs baseline II=16)
 * 2. Array partitioning to enable parallel memory access
 * 3. Loop unrolling for increased parallelism
 * 4. Target DSP utilization: ~50-100 DSPs (vs baseline 8 DSPs)
 * 
 * Optimization Pragmas:
 * - PIPELINE II=1: Target one iteration per cycle on inner loop
 * - ARRAY_PARTITION: Split arrays across multiple memory banks
 * - UNROLL: Fully or partially unroll inner loops for parallelism
 * 
 * Expected vs Baseline:
 * - Throughput: 16× higher (II: 16 → 1)
 * - DSPs: 8 → 50-100 (12× increase)
 * - Latency: Minor reduction (parallelism vs cycles)
 * - Memory bandwidth: May become bottleneck
 */

void matmul(int8_t *A, int8_t *B, int32_t *C, int size) {
    // Memory-mapped AXI interfaces for external DRAM access
    #pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=1024
    #pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=1024
    #pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=1024
    
    // Control interface for CPU communication
    #pragma HLS INTERFACE s_axilite port=A bundle=control
    #pragma HLS INTERFACE s_axilite port=B bundle=control
    #pragma HLS INTERFACE s_axilite port=C bundle=control
    #pragma HLS INTERFACE s_axilite port=size bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Local buffers for better memory access patterns
    // Partition to enable parallel access during dot product
    int8_t local_A[SIZE][SIZE];
    int8_t local_B[SIZE][SIZE];
    int32_t local_C[SIZE][SIZE];
    
    // Partition factor of 32 creates 32 memory banks
    // Allows all 32 elements to be accessed in parallel during dot product
    #pragma HLS ARRAY_PARTITION variable=local_A cyclic factor=32 dim=2
    #pragma HLS ARRAY_PARTITION variable=local_B cyclic factor=32 dim=1
    #pragma HLS ARRAY_PARTITION variable=local_C complete dim=0
    
    // Initialize local C to zero
    // Pipeline enables overlapped iterations
    init_c_row: for (int i = 0; i < SIZE; i++) {
        init_c_col: for (int j = 0; j < SIZE; j++) {
            #pragma HLS PIPELINE II=1
            local_C[i][j] = 0;
        }
    }
    
    // Load A and B from external memory
    // Burst transfers for sequential access (row-major)
    load_a_row: for (int i = 0; i < SIZE; i++) {
        load_a_col: for (int j = 0; j < SIZE; j++) {
            #pragma HLS PIPELINE II=1
            local_A[i][j] = A[i * SIZE + j];
        }
    }
    
    load_b_row: for (int i = 0; i < SIZE; i++) {
        load_b_col: for (int j = 0; j < SIZE; j++) {
            #pragma HLS PIPELINE II=1
            local_B[i][j] = B[i * SIZE + j];
        }
    }
    
    // Core matrix multiplication: C = A × B
    // Explicit optimizations for low II and high parallelism
    matmul_row: for (int i = 0; i < SIZE; i++) {
        matmul_col: for (int j = 0; j < SIZE; j++) {
            
            int32_t acc = 0;
            
            // Dot product: sum(A[i,k] * B[k,j])
            // PIPELINE II=1: Goal is one dot product element per cycle
            // UNROLL factor=32: Compute all 32 multiplications in parallel
            // Each unrolled iteration uses 1 DSP → 32 DSPs per dot product
            matmul_dot: for (int k = 0; k < SIZE; k++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS UNROLL factor=32
                acc += local_A[i][k] * local_B[k][j];
            }
            
            local_C[i][j] = acc;
        }
    }
    
    // Write results back to external memory
    // Sequential burst write for efficiency
    store_c_row: for (int i = 0; i < SIZE; i++) {
        store_c_col: for (int j = 0; j < SIZE; j++) {
            #pragma HLS PIPELINE II=1
            C[i * SIZE + j] = local_C[i][j];
        }
    }
}
