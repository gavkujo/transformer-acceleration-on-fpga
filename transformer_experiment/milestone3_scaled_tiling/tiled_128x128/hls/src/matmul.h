#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>

// Matrix dimensions
#define SIZE 128
#define TILE_SIZE 32
#define NUM_TILES 4  // SIZE / TILE_SIZE = 128 / 32 = 4

// Data types
typedef int8_t mat_in_t;
typedef int32_t mat_out_t;

// Top-level function
void matmul(
    const mat_in_t* A,
    const mat_in_t* B,
    mat_out_t* C,
    int size
);

#endif
