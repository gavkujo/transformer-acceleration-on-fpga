#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>

// Matrix dimensions
#define SIZE 64        // Full matrix: 64×64
#define TILE_SIZE 32   // Tile size: 32×32 (reuse optimized kernel)

// Function prototype
void matmul(int8_t *A, int8_t *B, int32_t *C, int size);

#endif
