/**
 * Testbench for Tiled 128×128 MatMul
 * Validates bit-exact correctness against PyTorch golden reference
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "matmul.h"

using namespace std;

// Test matrices (in row-major order)
static mat_in_t A[SIZE * SIZE];
static mat_in_t B[SIZE * SIZE];
static mat_out_t C[SIZE * SIZE];
static mat_out_t C_golden[SIZE * SIZE];

/**
 * Load test vector from file
 */
bool load_vector(const char* filename, void* data, size_t elem_size, size_t num_elems) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << filename << endl;
        return false;
    }
    
    if (elem_size == sizeof(int8_t)) {
        int8_t* ptr = (int8_t*)data;
        for (size_t i = 0; i < num_elems; i++) {
            int val;
            file >> val;
            ptr[i] = (int8_t)val;
        }
    } else if (elem_size == sizeof(int32_t)) {
        int32_t* ptr = (int32_t*)data;
        for (size_t i = 0; i < num_elems; i++) {
            file >> ptr[i];
        }
    }
    
    file.close();
    return true;
}

/**
 * Compare results with tolerance for accumulation errors
 */
bool verify_results() {
    int mismatches = 0;
    int max_diff = 0;
    
    for (int i = 0; i < SIZE * SIZE; i++) {
        int diff = abs(C[i] - C_golden[i]);
        if (diff > 0) {
            mismatches++;
            if (diff > max_diff) {
                max_diff = diff;
            }
            
            if (mismatches <= 10) {  // Print first 10 errors
                int row = i / SIZE;
                int col = i % SIZE;
                cerr << "MISMATCH at [" << row << "][" << col << "]: "
                     << "Got " << C[i] << ", Expected " << C_golden[i]
                     << " (diff=" << diff << ")" << endl;
            }
        }
    }
    
    if (mismatches > 0) {
        cerr << "\nTotal mismatches: " << mismatches << " / " << (SIZE * SIZE) << endl;
        cerr << "Max difference: " << max_diff << endl;
        return false;
    }
    
    return true;
}

int main() {
    cout << "========================================" << endl;
    cout << "  Tiled 128x128 MatMul Testbench" << endl;
    cout << "========================================" << endl;
    cout << "Matrix size: " << SIZE << "x" << SIZE << endl;
    cout << "Tile size: " << TILE_SIZE << "x" << TILE_SIZE << endl;
    cout << "Tiles: " << NUM_TILES << "x" << NUM_TILES << " grid" << endl;
    cout << "Tile reuse: 4× per tile (vs 2× in 64×64)" << endl;
    cout << endl;
    
    // Load test vectors
    cout << "Loading test vectors..." << endl;
    if (!load_vector("../test_vectors_128/A.dat", A, sizeof(mat_in_t), SIZE * SIZE)) {
        return 1;
    }
    if (!load_vector("../test_vectors_128/B.dat", B, sizeof(mat_in_t), SIZE * SIZE)) {
        return 1;
    }
    if (!load_vector("../test_vectors_128/C_golden.dat", C_golden, sizeof(mat_out_t), SIZE * SIZE)) {
        return 1;
    }
    cout << "Test vectors loaded successfully." << endl;
    cout << endl;
    
    // Initialize C to zero
    for (int i = 0; i < SIZE * SIZE; i++) {
        C[i] = 0;
    }
    
    // Run DUT
    cout << "Running matmul (128×128 with 4×4 tiles)..." << endl;
    matmul(A, B, C, SIZE);
    cout << "Matmul complete." << endl;
    cout << endl;
    
    // Verify results
    cout << "Verifying results..." << endl;
    if (verify_results()) {
        cout << "✓ PASS: All " << (SIZE * SIZE) << " elements match!" << endl;
        cout << endl;
        
        // Print sample values
        cout << "Sample results:" << endl;
        cout << "  C[0][0] = " << C[0] << " (expected: " << C_golden[0] << ")" << endl;
        cout << "  C[0][1] = " << C[1] << " (expected: " << C_golden[1] << ")" << endl;
        cout << "  C[63][63] = " << C[63*SIZE + 63] << " (expected: " << C_golden[63*SIZE + 63] << ")" << endl;
        cout << "  C[127][127] = " << C[127*SIZE + 127] << " (expected: " << C_golden[127*SIZE + 127] << ")" << endl;
        
        return 0;
    } else {
        cout << "✗ FAIL: Results do not match!" << endl;
        return 1;
    }
}
