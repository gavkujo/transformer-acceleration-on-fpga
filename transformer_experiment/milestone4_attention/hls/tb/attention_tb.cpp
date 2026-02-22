/**
 * Testbench for Single Attention Head
 * 
 * Tests attention implementation against PyTorch golden reference
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "../src/attention.h"

using namespace std;

// Test data (32 × 32 matrices)
static qkv_t Q[TOTAL_QKV_SIZE];
static qkv_t K[TOTAL_QKV_SIZE];
static qkv_t V[TOTAL_QKV_SIZE];
static output_t Out[TOTAL_QKV_SIZE];
static output_t Out_golden[TOTAL_QKV_SIZE];

/**
 * Load test vector from file (INT8)
 */
bool load_int8_vector(const char* filename, qkv_t* data, size_t num_elems) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << filename << endl;
        return false;
    }
    
    for (size_t i = 0; i < num_elems; i++) {
        int val;
        file >> val;
        data[i] = (qkv_t)val;
    }
    
    file.close();
    return true;
}

/**
 * Load test vector from file (FLOAT)
 */
bool load_float_vector(const char* filename, output_t* data, size_t num_elems) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << filename << endl;
        return false;
    }
    
    for (size_t i = 0; i < num_elems; i++) {
        float val;
        file >> val;
        data[i] = (output_t)val;
    }
    
    file.close();
    return true;
}

/**
 * Compare results with tolerance
 */
bool verify_results(float tolerance_percent = 5.0) {
    int mismatches = 0;
    float max_diff = 0;
    float max_rel_error = 0;
    
    for (int i = 0; i < TOTAL_QKV_SIZE; i++) {
        float hw_val = Out[i].to_float();
        float golden_val = Out_golden[i].to_float();
        
        float diff = fabs(hw_val - golden_val);
        float rel_error = 0;
        
        if (fabs(golden_val) > 0.01) {
            rel_error = (diff / fabs(golden_val)) * 100.0;
        }
        
        if (diff > max_diff) {
            max_diff = diff;
        }
        
        if (rel_error > max_rel_error) {
            max_rel_error = rel_error;
        }
        
        // Check against tolerance
        if (rel_error > tolerance_percent && diff > 1.0) {
            mismatches++;
            
            if (mismatches <= 10) {  // Print first 10 errors
                int row = i / D_MODEL;
                int col = i % D_MODEL;
                cerr << "MISMATCH at [" << row << "][" << col << "]: "
                     << "HW=" << hw_val << ", Golden=" << golden_val
                     << " (diff=" << diff << ", rel=" << rel_error << "%)" << endl;
            }
        }
    }
    
    cout << endl;
    cout << "Verification Statistics:" << endl;
    cout << "  Max absolute diff: " << max_diff << endl;
    cout << "  Max relative error: " << max_rel_error << "%" << endl;
    cout << "  Tolerance: " << tolerance_percent << "%" << endl;
    
    if (mismatches > 0) {
        cerr << "\nTotal mismatches: " << mismatches << " / " << TOTAL_QKV_SIZE << endl;
        return false;
    }
    
    return true;
}

int main() {
    cout << "========================================" << endl;
    cout << "  Attention Head Testbench" << endl;
    cout << "========================================" << endl;
    cout << "Configuration:" << endl;
    cout << "  Sequence length: " << SEQ_LEN << endl;
    cout << "  Model dimension: " << D_MODEL << endl;
    cout << "  Scale factor: " << SCALE_FACTOR << endl;
    cout << endl;
    
    // Load test vectors
    cout << "Loading test vectors..." << endl;
    if (!load_int8_vector("../../../../../models/test_vectors_32x32/Q_32x32.dat", Q, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_int8_vector("../../../../../models/test_vectors_32x32/K_32x32.dat", K, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_int8_vector("../../../../../models/test_vectors_32x32/V_32x32.dat", V, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_float_vector("../../../../../models/test_vectors_32x32/output_golden_32x32.dat", Out_golden, TOTAL_QKV_SIZE)) {
        return 1;
    }
    cout << "Test vectors loaded successfully." << endl;
    cout << endl;
    
    // Initialize output to zero
    for (int i = 0; i < TOTAL_QKV_SIZE; i++) {
        Out[i] = 0;
    }
    
    // Run DUT
    cout << "Running attention head..." << endl;
    attention(Q, K, V, Out);
    cout << "Attention computation complete." << endl;
    cout << endl;
    
    // Print sample values
    cout << "Sample Results:" << endl;
    cout << "  Q[0,0:4] = [" << Q[0] << ", " << Q[1] << ", " << Q[2] << ", " << Q[3] << "]" << endl;
    cout << "  K[0,0:4] = [" << K[0] << ", " << K[1] << ", " << K[2] << ", " << K[3] << "]" << endl;
    cout << "  V[0,0:4] = [" << V[0] << ", " << V[1] << ", " << V[2] << ", " << V[3] << "]" << endl;
    cout << "  Out[0,0:4] = [" << Out[0] << ", " << Out[1] << ", " << Out[2] << ", " << Out[3] << "]" << endl;
    cout << "  Golden[0,0:4] = [" << Out_golden[0] << ", " << Out_golden[1] << ", " << Out_golden[2] << ", " << Out_golden[3] << "]" << endl;
    cout << endl;
    
    // Verify results (allow 5% tolerance for fixed-point approximation)
    cout << "Verifying results..." << endl;
    if (verify_results(5.0)) {
        cout << "✓ PASS: All results within tolerance!" << endl;
        return 0;
    } else {
        cout << "✗ FAIL: Results do not match within tolerance!" << endl;
        return 1;
    }
}
