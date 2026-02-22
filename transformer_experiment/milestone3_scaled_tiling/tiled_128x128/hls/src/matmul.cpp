/**
 * Tiled 128×128 Matrix Multiplication
 * 
 * Scales the proven uncached tiling approach from 64×64 to 128×128
 * 
 * Key improvements over 64×64:
 * - 4×4 tile grid (vs 2×2) → Each tile reused 4× (vs 2×)
 * - 16× more work with same compute kernel
 * - Better amortization of tile load overhead
 * 
 * Algorithm:
 *   C[128×128] = A[128×128] × B[128×128]
 *   
 *   Decompose into 4×4 grid of 32×32 tiles:
 *   For each output tile C[ti, tj]:
 *     C[ti, tj] = Σ(tk=0 to 3) A[ti, tk] × B[tk, tj]
 *   
 *   Tile reuse pattern:
 *   - Each A[ti, tk] used 4× (across 4 columns tj)
 *   - Each B[tk, tj] used 4× (down 4 rows ti)
 *   - Total: 4× data reuse vs 2× in 64×64
 */

#include "matmul.h"

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Zero a tile (initialize output accumulator)
 */
static void zero_tile(mat_out_t tile[TILE_SIZE][TILE_SIZE]) {
#pragma HLS INLINE off
    
    zero_row: for (int i = 0; i < TILE_SIZE; i++) {
#pragma HLS PIPELINE II=1
        zero_col: for (int j = 0; j < TILE_SIZE; j++) {
            tile[i][j] = 0;
        }
    }
}

/**
 * Load a tile from global memory into local buffer
 */
static void load_tile(
    const mat_in_t* global,
    mat_in_t tile[TILE_SIZE][TILE_SIZE],
    int tile_row,
    int tile_col
) {
#pragma HLS INLINE off
    
    int row_offset = tile_row * TILE_SIZE;
    int col_offset = tile_col * TILE_SIZE;
    
    load_row: for (int i = 0; i < TILE_SIZE; i++) {
#pragma HLS PIPELINE II=1
        int global_row = row_offset + i;
        
        load_col: for (int j = 0; j < TILE_SIZE; j++) {
            int global_col = col_offset + j;
            int global_idx = global_row * SIZE + global_col;
            
            tile[i][j] = global[global_idx];
        }
    }
}

/**
 * Store a tile from local buffer to global memory
 */
static void store_tile(
    mat_out_t* global,
    mat_out_t tile[TILE_SIZE][TILE_SIZE],
    int tile_row,
    int tile_col
) {
#pragma HLS INLINE off
    
    int row_offset = tile_row * TILE_SIZE;
    int col_offset = tile_col * TILE_SIZE;
    
    store_row: for (int i = 0; i < TILE_SIZE; i++) {
#pragma HLS PIPELINE II=1
        int global_row = row_offset + i;
        
        store_col: for (int j = 0; j < TILE_SIZE; j++) {
            int global_col = col_offset + j;
            int global_idx = global_row * SIZE + global_col;
            
            global[global_idx] = tile[i][j];
        }
    }
}

/**
 * Compute single 32×32 tile matmul: C_tile += A_tile × B_tile
 * 
 * Same highly optimized kernel from pipelined_32x32:
 * - 512 DSPs, II=1, 38 cycles
 * - Array partitioning factor=32
 * - Full unrolling on dot product
 */
static void compute_tile(
    mat_in_t A_tile[TILE_SIZE][TILE_SIZE],
    mat_in_t B_tile[TILE_SIZE][TILE_SIZE],
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE]
) {
#pragma HLS INLINE off
    
    // Array partitioning for parallel access (same as pipelined_32x32)
#pragma HLS ARRAY_PARTITION variable=A_tile cyclic factor=32 dim=2
#pragma HLS ARRAY_PARTITION variable=B_tile cyclic factor=32 dim=1
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0
    
    tile_row: for (int i = 0; i < TILE_SIZE; i++) {
        tile_col: for (int j = 0; j < TILE_SIZE; j++) {
            
            mat_out_t acc = 0;
            
            // Dot product: 32 parallel MACs
            tile_dot: for (int k = 0; k < TILE_SIZE; k++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=32
                acc += A_tile[i][k] * B_tile[k][j];
            }
            
            // Accumulate (for tk loop reduction)
            C_tile[i][j] += acc;
        }
    }
}

// ============================================================================
// Top-Level Function
// ============================================================================

void matmul(
    const mat_in_t* A,
    const mat_in_t* B,
    mat_out_t* C,
    int size
) {
    // Interface pragmas
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=16384
#pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=16384
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=16384
#pragma HLS INTERFACE s_axilite port=A bundle=control
#pragma HLS INTERFACE s_axilite port=B bundle=control
#pragma HLS INTERFACE s_axilite port=C bundle=control
#pragma HLS INTERFACE s_axilite port=size bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Local tile buffers (reused across iterations)
    mat_in_t A_tile[TILE_SIZE][TILE_SIZE];
    mat_in_t B_tile[TILE_SIZE][TILE_SIZE];
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE];
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0
    
    // Triple-nested tile loop: Standard blocked matmul algorithm
    // C[ti, tj] = Σ(tk) A[ti, tk] × B[tk, tj]
    tile_i: for (int ti = 0; ti < NUM_TILES; ti++) {
        tile_j: for (int tj = 0; tj < NUM_TILES; tj++) {
            
            // Initialize output tile
            zero_tile(C_tile);
            
            // Reduction over k dimension
            tile_k: for (int tk = 0; tk < NUM_TILES; tk++) {
                // Load tiles for this multiplication
                load_tile(A, A_tile, ti, tk);
                load_tile(B, B_tile, tk, tj);
                
                // Accumulate: C[ti, tj] += A[ti, tk] × B[tk, tj]
                compute_tile(A_tile, B_tile, C_tile);
            }
            
            // Write result back to global memory
            store_tile(C, C_tile, ti, tj);
        }
    }
}
