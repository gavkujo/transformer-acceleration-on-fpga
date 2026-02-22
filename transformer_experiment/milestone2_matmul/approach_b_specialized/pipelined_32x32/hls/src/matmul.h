#ifndef MATMUL_H
#define MATMUL_H

#include <stdint.h>

// Matrix dimensions
#define SIZE 32

// Function prototype
void matmul(int8_t *A, int8_t *B, int32_t *C, int size);

#endif
