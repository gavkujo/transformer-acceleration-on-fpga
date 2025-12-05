#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>

// Matrix dimensions for baseline version
#define M 16  // Rows of A and C
#define K 16  // Cols of A, Rows of B
#define N 16  // Cols of B and C

/**
 * Baseline 16x16 INT8 Matrix Multiplication
 * 
 * Computes: C = A × B
 * Where:
 *   - A is M×K (16×16) INT8 matrix
 *   - B is K×N (16×16) INT8 matrix  
 *   - C is M×N (16×16) INT32 matrix
 * 
 * Design Characteristics:
 *   - Simple triple-nested loop
 *   - No optimization pragmas (baseline for comparison)
 *   - Sequential computation
 *   - Memory-mapped interfaces (not streaming)
 * 
 * Purpose:
 *   - Establish functional correctness
 *   - Measure baseline performance (latency, resources)
 *   - Reference for comparing optimized versions
 * 
 * @param A Input matrix A (M×K) in row-major order
 * @param B Input matrix B (K×N) in row-major order
 * @param C Output matrix C (M×N) in row-major order
 */
void matmul(int8_t A[M*K], int8_t B[K*N], int32_t C[M*N]);

#endif // MATMUL_H
