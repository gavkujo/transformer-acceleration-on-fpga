#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>

// Matrix dimensions
#define SIZE 64
#define TILE_SIZE 32
#define NUM_TILES 2  // SIZE / TILE_SIZE = 64 / 32 = 2

// Data types
typedef int8_t mat_in_t;
typedef int32_t mat_out_t;

// Top-level function
void matmul(
    const mat_in_t* A,    // [SIZE][SIZE] in row-major
    const mat_in_t* B,    // [SIZE][SIZE] in row-major
    mat_out_t* C,         // [SIZE][SIZE] in row-major
    int size              // Matrix dimension (always SIZE=64)
);

#endif
