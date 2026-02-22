#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cmath>
#include "../src/matmul.h"

using namespace std;

/*
 * Testbench for 32×32 Pipelined Matrix Multiplication
 * --------------------------------------------------
 * 
 * Verification Strategy:
 * 1. Load golden reference from PyTorch (generate_test_vectors.py --size 32)
 * 2. Execute HLS matmul kernel
 * 3. Compare results element-by-element
 * 4. Report mismatches and statistics
 * 
 * File Format (.dat):
 * - A.dat: 1024 int8 values (32×32 row-major)
 * - B.dat: 1024 int8 values (32×32 row-major)
 * - C_golden.dat: 1024 int32 values (32×32 row-major)
 * 
 * Pass Criteria:
 * - Bit-exact match with golden reference
 * - No overflow in accumulation (INT32 sufficient for INT8)
 */

// Helper: Load INT8 matrix from file
bool load_int8_matrix(const char* filename, int8_t* matrix, int size) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << filename << endl;
        return false;
    }
    
    for (int i = 0; i < size * size; i++) {
        int val;
        file >> val;
        matrix[i] = (int8_t)val;
    }
    
    file.close();
    return true;
}

// Helper: Load INT32 matrix from file
bool load_int32_matrix(const char* filename, int32_t* matrix, int size) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << filename << endl;
        return false;
    }
    
    for (int i = 0; i < size * size; i++) {
        file >> matrix[i];
    }
    
    file.close();
    return true;
}

// Helper: Print first N elements for debugging
void print_matrix_sample(const char* name, int32_t* matrix, int size, int n=5) {
    cout << name << " (first " << n << "×" << n << "):" << endl;
    for (int i = 0; i < n && i < size; i++) {
        for (int j = 0; j < n && j < size; j++) {
            cout << matrix[i * size + j] << " ";
        }
        cout << endl;
    }
}

int main() {
    cout << "========================================" << endl;
    cout << "  32×32 Pipelined Matmul Testbench" << endl;
    cout << "========================================" << endl;
    
    // SIZE is defined in matmul.h
    const int N = SIZE * SIZE;
    
    // Allocate matrices
    int8_t *A = new int8_t[N];
    int8_t *B = new int8_t[N];
    int32_t *C = new int32_t[N];
    int32_t *C_golden = new int32_t[N];
    
    // Load test vectors from PyTorch golden reference
    cout << "\n[1] Loading Test Vectors..." << endl;
    string test_dir = "../../../../../../models/pytorch/test_vectors_32/";
    
    if (!load_int8_matrix((test_dir + "A.dat").c_str(), A, SIZE)) {
        cerr << "FAILED: Could not load A.dat" << endl;
        cerr << "Run: python generate_test_vectors.py --size 32" << endl;
        delete[] A; delete[] B; delete[] C; delete[] C_golden;
        return 1;
    }
    
    if (!load_int8_matrix((test_dir + "B.dat").c_str(), B, SIZE)) {
        cerr << "FAILED: Could not load B.dat" << endl;
        delete[] A; delete[] B; delete[] C; delete[] C_golden;
        return 1;
    }
    
    if (!load_int32_matrix((test_dir + "C_golden.dat").c_str(), C_golden, SIZE)) {
        cerr << "FAILED: Could not load C_golden.dat" << endl;
        delete[] A; delete[] B; delete[] C; delete[] C_golden;
        return 1;
    }
    
    cout << "✓ Test vectors loaded" << endl;
    
    // Execute DUT (Design Under Test)
    cout << "\n[2] Running HLS Matmul..." << endl;
    matmul(A, B, C, SIZE);
    cout << "✓ Execution complete" << endl;
    
    // Verify against golden reference
    cout << "\n[3] Verifying Results..." << endl;
    
    int mismatches = 0;
    int max_error = 0;
    double total_abs_error = 0;
    
    for (int i = 0; i < N; i++) {
        int32_t error = abs(C[i] - C_golden[i]);
        total_abs_error += error;
        
        if (error > max_error) {
            max_error = error;
        }
        
        if (C[i] != C_golden[i]) {
            mismatches++;
            if (mismatches <= 5) {  // Print first 5 mismatches
                int row = i / SIZE;
                int col = i % SIZE;
                cout << "  MISMATCH at [" << row << "," << col << "]: "
                     << "HLS=" << C[i] << " Golden=" << C_golden[i]
                     << " Error=" << error << endl;
            }
        }
    }
    
    // Statistics
    cout << "\n========================================" << endl;
    cout << "  Verification Results" << endl;
    cout << "========================================" << endl;
    cout << "Total elements:  " << N << endl;
    cout << "Mismatches:      " << mismatches << endl;
    cout << "Match rate:      " << (100.0 * (N - mismatches) / N) << "%" << endl;
    cout << "Max error:       " << max_error << endl;
    cout << "Avg abs error:   " << (total_abs_error / N) << endl;
    
    // Sample outputs for visual inspection
    cout << "\n[4] Sample Outputs:" << endl;
    print_matrix_sample("C_HLS", C, SIZE, 5);
    cout << endl;
    print_matrix_sample("C_Golden", C_golden, SIZE, 5);
    
    // Pass/Fail
    cout << "\n========================================" << endl;
    if (mismatches == 0) {
        cout << "  ✓ TEST PASSED" << endl;
        cout << "  Bit-exact match with golden reference" << endl;
    } else {
        cout << "  ✗ TEST FAILED" << endl;
        cout << "  " << mismatches << " mismatches found" << endl;
    }
    cout << "========================================" << endl;
    
    // Cleanup
    delete[] A;
    delete[] B;
    delete[] C;
    delete[] C_golden;
    
    return (mismatches == 0) ? 0 : 1;
}
