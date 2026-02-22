/**
 * Multi-Head Attention Testbench
 * 
 * Tests multihead_attention implementation against PyTorch golden reference
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "../src/multihead_attention.h"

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
 * Verify results against golden reference
 */
bool verify_results(const output_t* computed, const output_t* golden, size_t num_elems, float tolerance = 0.05f) {
    
    float max_abs_diff = 0.0f;
    float max_rel_error = 0.0f;
    int num_mismatches = 0;
    
    for (size_t i = 0; i < num_elems; i++) {
        float comp_val = (float)computed[i];
        float gold_val = (float)golden[i];
        
        float abs_diff = fabs(comp_val - gold_val);
        float rel_error = 0.0f;
        
        if (fabs(gold_val) > 1e-6f) {
            rel_error = abs_diff / fabs(gold_val);
        } else if (abs_diff > 1e-6f) {
            rel_error = 1.0f;  // Large relative error for small golden values
        }
        
        max_abs_diff = max(max_abs_diff, abs_diff);
        max_rel_error = max(max_rel_error, rel_error);
        
        if (rel_error > tolerance) {
            num_mismatches++;
            
            // Print first few mismatches for debugging
            if (num_mismatches <= 5) {
                int row = i / D_MODEL;
                int col = i % D_MODEL;
                cout << "  Mismatch [" << row << "," << col << "]: ";
                cout << "computed=" << comp_val << ", golden=" << gold_val;
                cout << ", abs_diff=" << abs_diff << ", rel_error=" << (rel_error*100) << "%" << endl;
            }
        }
    }
    
    cout << endl;
    cout << "Verification Statistics:" << endl;
    cout << "  Max absolute diff: " << max_abs_diff << endl;
    cout << "  Max relative error: " << (max_rel_error * 100) << "%" << endl;
    cout << "  Tolerance: " << (tolerance * 100) << "%" << endl;
    
    if (num_mismatches == 0) {
        cout << "✓ PASS: All results within tolerance!" << endl;
        return true;
    } else {
        cout << endl << "Total mismatches: " << num_mismatches << " / " << num_elems << endl;
        cout << "✗ FAIL: Results do not match within tolerance!" << endl;
        return false;
    }
}

/**
 * Print sample values for debugging
 */
void print_sample_values() {
    cout << endl << "Sample Input Values:" << endl;
    cout << "Q[0,0:4] = [";
    for (int i = 0; i < 4; i++) {
        cout << (int)Q[i] << (i < 3 ? ", " : "");
    }
    cout << "]" << endl;
    
    cout << "K[0,0:4] = [";
    for (int i = 0; i < 4; i++) {
        cout << (int)K[i] << (i < 3 ? ", " : "");
    }
    cout << "]" << endl;
    
    cout << "V[0,0:4] = [";
    for (int i = 0; i < 4; i++) {
        cout << (int)V[i] << (i < 3 ? ", " : "");
    }
    cout << "]" << endl;
    
    cout << endl << "Sample Output Values:" << endl;
    cout << "Computed[0,0:4] = [";
    for (int i = 0; i < 4; i++) {
        cout << (float)Out[i] << (i < 3 ? ", " : "");
    }
    cout << "]" << endl;
    
    cout << "Golden[0,0:4] = [";
    for (int i = 0; i < 4; i++) {
        cout << (float)Out_golden[i] << (i < 3 ? ", " : "");
    }
    cout << "]" << endl;
}

int main() {
    cout << "============================================" << endl;
    cout << "  Multi-Head Attention Testbench" << endl;
    cout << "============================================" << endl;
    cout << "Configuration:" << endl;
    cout << "  Sequence length: " << SEQ_LEN << endl;
    cout << "  Model dimension: " << D_MODEL << endl;
    cout << "  Number of heads: " << NUM_HEADS << endl;
    cout << "  Head dimension: " << D_HEAD << endl;
    cout << "  Matrix size: " << SEQ_LEN << " × " << D_MODEL << " = " << TOTAL_QKV_SIZE << " elements" << endl;
    cout << endl;
    
    // Load test vectors
    cout << "Loading test vectors..." << endl;
    if (!load_int8_vector("../../../../models/test_vectors_multihead/Q_32x32_multihead.dat", Q, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_int8_vector("../../../../models/test_vectors_multihead/K_32x32_multihead.dat", K, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_int8_vector("../../../../models/test_vectors_multihead/V_32x32_multihead.dat", V, TOTAL_QKV_SIZE)) {
        return 1;
    }
    if (!load_float_vector("../../../../models/test_vectors_multihead/output_golden_32x32_multihead.dat", Out_golden, TOTAL_QKV_SIZE)) {
        return 1;
    }
    
    cout << "✓ Test vectors loaded successfully" << endl;
    
    // Initialize output
    for (size_t i = 0; i < TOTAL_QKV_SIZE; i++) {
        Out[i] = 0;
    }
    
    print_sample_values();
    
    // Run multi-head attention
    cout << endl << "Running multi-head attention..." << endl;
    multihead_attention(Q, K, V, Out);
    cout << "✓ Multi-head attention completed" << endl;
    
    // Verify results
    cout << endl << "Verifying results..." << endl;
    bool success = verify_results(Out, Out_golden, TOTAL_QKV_SIZE);
    
    if (success) {
        return 0;  // Success
    } else {
        return 1;  // Failure
    }
}