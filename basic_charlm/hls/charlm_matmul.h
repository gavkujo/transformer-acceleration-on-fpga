#ifndef CHARLM_MATMUL_H
#define CHARLM_MATMUL_H

#include <ap_int.h>

#ifndef D_MODEL
#define D_MODEL 256
#endif
#ifndef D_OUT
#define D_OUT   256
#endif

// Output quantisation scale applied after the integer accumulate.
// acc = sum of up to 256 products of int8*int8, max ~256*127*127 = ~4M.
// MATMUL_SCALE=0.1 clips this to INT8. Driver multiplies result by
// (10.0 * input_scale * weight_scale) to recover float values.
#define MATMUL_SCALE 0.1f

// Mode register values:
//   MATMUL_MODE_LOAD    — burst-read W_load[D_OUT*D_MODEL] from DDR into on-chip
//                         BRAM. Call ONCE per tile at startup. Cost: 64 KB DDR.
//   MATMUL_MODE_COMPUTE — read X[D_MODEL] from DDR, compute Y = X @ W_bram.T,
//                         write Y[D_OUT] to DDR. Per-token cost: 512 bytes total.
//                         W never touches DDR during inference.
#define MATMUL_MODE_COMPUTE 0
#define MATMUL_MODE_LOAD    1

void charlm_matmul(
    const ap_int<8> X[D_MODEL],               // COMPUTE: input  | LOAD: ignored
    const ap_int<8> W_load[D_MODEL * D_OUT],  // LOAD: weights   | COMPUTE: ignored
    ap_int<8>       Y[D_OUT],                 // COMPUTE: output | LOAD: ignored
    int             mode                      // MATMUL_MODE_LOAD or MATMUL_MODE_COMPUTE
);

#endif