#include "matmul.h"

/**
 * Baseline 16x16 INT8 Matrix Multiplication Implementation
 * 
 * Algorithm: Standard triple-nested loop matrix multiplication
 *   for i in 0..M:
 *     for j in 0..N:
 *       sum = 0
 *       for k in 0..K:
 *         sum += A[i,k] * B[k,j]
 *       C[i,j] = sum
 * 
 * Matrix Layout (Row-Major):
 *   - A[i,k] located at index: i*K + k
 *   - B[k,j] located at index: k*N + j
 *   - C[i,j] located at index: i*N + j
 * 
 * HLS Considerations:
 *   - No pragmas in baseline (establish reference)
 *   - All loops are sequential
 *   - Accumulation uses INT32 to prevent overflow
 *   - INT8 × INT8 → INT32 (max 16 accumulations safe for ±127 values)
 * 
 * Performance Expectations:
 *   - Latency: O(M*N*K) = 4096 cycles (one MAC per cycle)
 *   - Throughput: Low (fully sequential)
 *   - DSP Usage: Minimal (no parallelism)
 *   - BRAM Usage: Arrays in local memory
 */
void matmul(int8_t A[M*K], int8_t B[K*N], int32_t C[M*N]) {
    // Interface pragmas for KR260 deployment
    #pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0
    #pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1
    #pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2
    #pragma HLS INTERFACE s_axilite port=A bundle=control
    #pragma HLS INTERFACE s_axilite port=B bundle=control
    #pragma HLS INTERFACE s_axilite port=C bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Triple nested loop for matrix multiplication
    // Outer loop: iterate over rows of A
    row_loop: for (int i = 0; i < M; i++) {
        
        // Middle loop: iterate over columns of B
        col_loop: for (int j = 0; j < N; j++) {
            
            // Initialize accumulator for C[i,j]
            int32_t sum = 0;
            
            // Inner loop: dot product of row i of A with column j of B
            dot_loop: for (int k = 0; k < K; k++) {
                // Multiply-accumulate operation
                // A[i,k] * B[k,j] -> promote to int32 for accumulation
                sum += (int32_t)A[i*K + k] * (int32_t)B[k*N + j];
            }
            
            // Store result
            C[i*N + j] = sum;
        }
    }
}
