/**
 * Tiled 64×64 Matrix Multiplication with Coarse-Grain Dataflow
 * 
 * STRATEGY: Use #pragma HLS DATAFLOW to overlap tile operations
 * 
 * Key differences from previous approaches:
 * 
 * 1. Uncached tiled (baseline): Sequential load → compute → store for each tile
 *    - Problem: Idle time between stages (no overlap)
 *    - 16,881 cycles, 98.2% in memory
 * 
 * 2. Cached tiled (failed): Pre-load all tiles, compute from cache
 *    - Problem: Indirect indexing broke array partitioning → 27× slower compute
 *    - 16,695 cycles, compute regressed to 1,030 cyc/tile
 * 
 * 3. Dataflow tiled (this): Process tiles in overlapping pipeline
 *    - Solution: DATAFLOW at tile granularity (not element-level)
 *    - While computing tile N, load tile N+1 in parallel
 *    - Expected: Hide load latency (~1,000 cycles saved per overlap)
 * 
 * Dataflow granularity:
 *   - Coarse-grain: Each tile is a "task", dataflow between tiles
 *   - NOT fine-grain element streaming (that causes timing violations)
 *   - Buffers passed by value (HLS copies into FIFOs automatically)
 */

#include "matmul.h"

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Zero a tile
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
 * Load a tile from global memory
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
 * Store a tile to global memory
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
 * Same optimized kernel as pipelined_32x32 (512 DSPs, 38 cycles)
 */
static void compute_tile(
    mat_in_t A_tile[TILE_SIZE][TILE_SIZE],
    mat_in_t B_tile[TILE_SIZE][TILE_SIZE],
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE]
) {
#pragma HLS INLINE off
    
    // Array partitioning for parallel access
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
            
            C_tile[i][j] += acc;
        }
    }
}

// ============================================================================
// Dataflow Processing Functions
// ============================================================================

/**
 * Process a single output tile C[ti][tj]
 * 
 * Loads required A and B tiles, computes result, stores back
 * DATAFLOW pragma enables pipelining across multiple calls
 */
static void process_output_tile(
    const mat_in_t* A,
    const mat_in_t* B,
    mat_out_t* C,
    int ti,  // Output tile row
    int tj   // Output tile col
) {
#pragma HLS INLINE off
    
    // Local buffers for tiles (will be optimized into registers/BRAM)
    mat_in_t A_tile[TILE_SIZE][TILE_SIZE];
    mat_in_t B_tile[TILE_SIZE][TILE_SIZE];
    mat_out_t C_tile[TILE_SIZE][TILE_SIZE];
#pragma HLS ARRAY_PARTITION variable=C_tile complete dim=0
    
    // Initialize C tile
    zero_tile(C_tile);
    
    // Reduction over k dimension
    tile_k: for (int tk = 0; tk < NUM_TILES; tk++) {
        // Load A[ti][tk] and B[tk][tj]
        load_tile(A, A_tile, ti, tk);
        load_tile(B, B_tile, tk, tj);
        
        // Compute C[ti][tj] += A[ti][tk] × B[tk][tj]
        compute_tile(A_tile, B_tile, C_tile);
    }
    
    // Store result
    store_tile(C, C_tile, ti, tj);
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
    
    // Process all output tiles with DATAFLOW
    // HLS will attempt to overlap execution of successive iterations
    tile_i: for (int ti = 0; ti < NUM_TILES; ti++) {
        tile_j: for (int tj = 0; tj < NUM_TILES; tj++) {
#pragma HLS DATAFLOW
            
            // Process this output tile
            // While this executes, next iteration can start loading tiles
            process_output_tile(A, B, C, ti, tj);
        }
    }
}
