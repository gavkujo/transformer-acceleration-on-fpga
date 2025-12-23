/**
 * Debug Testbench - Head 0 Only
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "../src/multihead_attention.h"

using namespace std;

// Declare the debug function
void multihead_attention_head0_only(
    const qkv_t* Q,
    const qkv_t* K, 
    const qkv_t* V,
    output_t* Out
);

// Test data
static qkv_t Q[TOTAL_QKV_SIZE];
static qkv_t K[TOTAL_QKV_SIZE];
static qkv_t V[TOTAL_QKV_SIZE];
static output_t Out[TOTAL_QKV_SIZE];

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

int main() {
    cout << "=== DEBUG: Head 0 Only Test ===" << endl;
    
    // Load input data (same as multi-head)
    if (!load_int8_vector("../../../../../models/test_vectors_multihead/Q_32x32_multihead.dat", Q, TOTAL_QKV_SIZE)) return 1;
    if (!load_int8_vector("../../../../../models/test_vectors_multihead/K_32x32_multihead.dat", K, TOTAL_QKV_SIZE)) return 1;
    if (!load_int8_vector("../../../../../models/test_vectors_multihead/V_32x32_multihead.dat", V, TOTAL_QKV_SIZE)) return 1;
    
    cout << "✓ Test vectors loaded" << endl;
    
    // Show input for head 0 (first 8 columns)
    cout << "Input Head 0:" << endl;
    cout << "Q[0,0:4] = [" << (int)Q[0] << ", " << (int)Q[1] << ", " << (int)Q[2] << ", " << (int)Q[3] << "]" << endl;
    cout << "K[0,0:4] = [" << (int)K[0] << ", " << (int)K[1] << ", " << (int)K[2] << ", " << (int)K[3] << "]" << endl;
    cout << "V[0,0:4] = [" << (int)V[0] << ", " << (int)V[1] << ", " << (int)V[2] << ", " << (int)V[3] << "]" << endl;
    
    // Run head 0 only
    multihead_attention_head0_only(Q, K, V, Out);
    
    cout << "✓ Head 0 attention completed" << endl;
    
    // Show output for head 0 (should match [28, -43, 3, -45])
    cout << "Output Head 0:" << endl;  
    cout << "Out[0,0:4] = [" << (float)Out[0] << ", " << (float)Out[1] << ", " << (float)Out[2] << ", " << (float)Out[3] << "]" << endl;
    cout << "Expected   = [28, -43, 3, -45]" << endl;
    
    // Check if columns 8-31 are zero (they should be since we only processed head 0)
    cout << "Out[0,8:12] = [" << (float)Out[8] << ", " << (float)Out[9] << ", " << (float)Out[10] << ", " << (float)Out[11] << "]" << endl;
    cout << "Expected    = [0, 0, 0, 0] (should be zero)" << endl;
    
    return 0;
}