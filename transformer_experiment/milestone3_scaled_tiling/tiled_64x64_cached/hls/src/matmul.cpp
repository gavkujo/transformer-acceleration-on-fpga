/**
 * Tiled 64×64 Matrix Multiplication with Tile Caching
 * 
 * KEY OPTIMIZATION: Pre-load all tiles into on-chip cache to eliminate redundant DRAM accesses
 * 
 * Previous (uncached) implementation:
 *   - 16 tile loads: 8 A tiles + 8 B tiles
 *   - 50% redundant: A₀₀ loaded 2× (for C₀₀ and C₀₁), B₀₀ loaded 2× (for C₀₀ and C₁₀)
 *   - 16,577 cycles in memory transfers (98.2% of time)
 * 
 * Cached implementation:
 *   - Phase 1: Load all tiles once (4 A tiles + 4 B tiles = 8 loads)
 *   - Phase 2: Compute from cache (zero redundant DRAM accesses)
 *   - Expected: ~50% memory reduction → ~8,600 total cycles
 * 
 * Cache structure:
 *   A_cache[NUM_TILES][NUM_TILES][TILE_SIZE][TILE_SIZE]  // [ti][tk] indexing
 *   B_cache[NUM_TILES][NUM_TILES][TILE_SIZE][TILE_SIZE]  // [tk][tj] indexing
 */

#include "matmul.h"

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Zero a tile (initialize accumulator)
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
 * Load a tile from global memory into tile cache
 * 
 * @param global Pointer to global matrix (SIZE × SIZE)
 * @param tile Local buffer to store tile (TILE_SIZE × TILE_SIZE)
 * @param tile_row Tile row index (0 or 1)
 * @param tile_col Tile col index (0 or 1)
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
 * REUSES optimized kernel from pipelined_32x32:
 *   - Array partitioning (factor=32)
 *   - Full unrolling (factor=32)
 *   - Pipeline II=1
 *   - 512 DSPs
 */
static void compute_tile(
    mat_in_t A_tile[TILE_SIZE][TILE_SIZE],
    mat_in_t B_tile[TILE_SIZE][TILE_SIZE],
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE]
) {
#pragma HLS INLINE off
    
    // Array partitioning for parallel access (enable II=1)
#pragma HLS ARRAY_PARTITION variable=A_tile cyclic factor=32 dim=2
#pragma HLS ARRAY_PARTITION variable=B_tile cyclic factor=32 dim=1
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0
    
    tile_row: for (int i = 0; i < TILE_SIZE; i++) {
        tile_col: for (int j = 0; j < TILE_SIZE; j++) {
#pragma HLS PIPELINE II=1
            
            mat_out_t acc = 0;
            
            tile_dot: for (int k = 0; k < TILE_SIZE; k++) {
#pragma HLS UNROLL factor=32
                acc += A_tile[i][k] * B_tile[k][j];
            }
            
            // Accumulate (for tk loop in main function)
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
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=4096
#pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=4096
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=4096
#pragma HLS INTERFACE s_axilite port=A bundle=control
#pragma HLS INTERFACE s_axilite port=B bundle=control
#pragma HLS INTERFACE s_axilite port=C bundle=control
#pragma HLS INTERFACE s_axilite port=size bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // ========================================================================
    // TILE CACHE: On-chip storage for all tiles
    // ========================================================================
    // A_cache[ti][tk]: A tile at row ti, reduction dimension tk
    // B_cache[tk][tj]: B tile at reduction tk, column tj
    static mat_in_t A_cache[NUM_TILES][NUM_TILES][TILE_SIZE][TILE_SIZE];
    static mat_in_t B_cache[NUM_TILES][NUM_TILES][TILE_SIZE][TILE_SIZE];
    
    // C tiles computed on-the-fly (not cached, written directly)
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE];
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0
    
    // ========================================================================
    // PHASE 1: LOAD ALL TILES INTO CACHE (once!)
    // ========================================================================
    // Load all A tiles: A[ti][tk] for ti, tk in {0, 1}
    load_A_ti: for (int ti = 0; ti < NUM_TILES; ti++) {
        load_A_tk: for (int tk = 0; tk < NUM_TILES; tk++) {
            load_tile(A, A_cache[ti][tk], ti, tk);
        }
    }
    
    // Load all B tiles: B[tk][tj] for tk, tj in {0, 1}
    load_B_tk: for (int tk = 0; tk < NUM_TILES; tk++) {
        load_B_tj: for (int tj = 0; tj < NUM_TILES; tj++) {
            load_tile(B, B_cache[tk][tj], tk, tj);
        }
    }
    
    // ========================================================================
    // PHASE 2: COMPUTE FROM CACHE (zero DRAM reads!)
    // ========================================================================
    // Standard blocked matmul algorithm
    tile_i: for (int ti = 0; ti < NUM_TILES; ti++) {
        tile_j: for (int tj = 0; tj < NUM_TILES; tj++) {
            
            // Initialize C tile for accumulation
            zero_tile(C_tile);
            
            // Reduction over k dimension: C[ti,tj] = Σ(tk) A[ti,tk] × B[tk,tj]
            tile_k: for (int tk = 0; tk < NUM_TILES; tk++) {
                // Access from CACHE (not DRAM!)
                compute_tile(A_cache[ti][tk], B_cache[tk][tj], C_tile);
            }
            
            // Write result back to DRAM
            store_tile(C, C_tile, ti, tj);
        }
    }
}
