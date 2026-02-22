/**
 * Milestone 6: KV Cache Attention Testbench
 *
 * Simulates 32 autoregressive steps:
 *   t=0 : cache empty, insert K[0]/V[0], attend → Out[0]
 *   t=1 : cache has 1 token, insert K[1]/V[1], attend → Out[1]
 *   ...
 *   t=31: cache has 31 tokens, insert K[31]/V[31], attend → Out[31]
 *
 * At each step t, Q[t] attends over tokens {0, 1, ..., t}  (causal mask).
 * Golden reference is PyTorch causal attention with integer /3 scaling.
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "../src/kv_cache_attention.h"

using namespace std;

#define SEQ_LEN 32
#define VECTORS_DIR "../../../../models/test_vectors_kvcache/"

// Full input matrices (reuse same INT8 random data as M4/M5)
static qkv_t  Q_full[SEQ_LEN * D_MODEL];
static qkv_t  K_full[SEQ_LEN * D_MODEL];
static qkv_t  V_full[SEQ_LEN * D_MODEL];

// Golden causal output: Out_golden[t, d] = expected output at step t
static float  Out_golden[SEQ_LEN * D_MODEL];

// HLS K/V cache (simulated persistent BRAM)
static qkv_t  K_cache[CACHE_SIZE];
static qkv_t  V_cache[CACHE_SIZE];

// Collected outputs from HLS calls
static float  Out_hls[SEQ_LEN * D_MODEL];

// ============================================================================
// Helpers
// ============================================================================

bool load_int8(const char* path, qkv_t* buf, int n) {
    ifstream f(path);
    if (!f) { cerr << "Cannot open " << path << "\n"; return false; }
    for (int i = 0; i < n; i++) { int v; f >> v; buf[i] = (qkv_t)v; }
    return true;
}

bool load_float(const char* path, float* buf, int n) {
    ifstream f(path);
    if (!f) { cerr << "Cannot open " << path << "\n"; return false; }
    for (int i = 0; i < n; i++) f >> buf[i];
    return true;
}

// ============================================================================
// main
// ============================================================================

int main() {
    cout << "================================================\n";
    cout << "  Milestone 6: KV Cache Attention Testbench\n";
    cout << "================================================\n";
    cout << "MAX_SEQ=" << MAX_SEQ_LEN << "  D_MODEL=" << D_MODEL
         << "  HEADS=" << NUM_HEADS << "  D_HEAD=" << D_HEAD << "\n\n";

    // Load inputs
    if (!load_int8(VECTORS_DIR  "Q_32x32_kvcache.dat",              Q_full, SEQ_LEN * D_MODEL)) return 1;
    if (!load_int8(VECTORS_DIR  "K_32x32_kvcache.dat",              K_full, SEQ_LEN * D_MODEL)) return 1;
    if (!load_int8(VECTORS_DIR  "V_32x32_kvcache.dat",              V_full, SEQ_LEN * D_MODEL)) return 1;
    if (!load_float(VECTORS_DIR "output_golden_kvcache.dat", Out_golden, SEQ_LEN * D_MODEL)) return 1;
    cout << "✓ Test vectors loaded\n";
    cout << "Q[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << (int)Q_full[i] << (i<3?", ":"");
    cout << "]\n\n";

    // Initialise cache to zero
    for (int i = 0; i < CACHE_SIZE; i++) { K_cache[i] = 0; V_cache[i] = 0; }

    // Autoregressive loop — 32 tokens
    int mismatches = 0;
    float max_rel  = 0;
    float max_abs  = 0;

    cout << "Running 32 autoregressive steps...\n";
    for (int t = 0; t < SEQ_LEN; t++) {

        // Pointers to current token row
        qkv_t* Q_t = Q_full + t * D_MODEL;
        qkv_t* K_t = K_full + t * D_MODEL;
        qkv_t* V_t = V_full + t * D_MODEL;

        output_t Out_t[D_MODEL];

        // Call HLS kernel — cache_len = t (tokens 0..t-1 already stored)
        kv_cache_attention(Q_t, K_t, V_t, K_cache, V_cache, t, Out_t);

        // Store computed output
        for (int d = 0; d < D_MODEL; d++) {
            Out_hls[t * D_MODEL + d] = (float)Out_t[d];
        }

        // Verify this token's output
        for (int d = 0; d < D_MODEL; d++) {
            float got    = (float)Out_t[d];
            float golden = Out_golden[t * D_MODEL + d];
            float diff   = fabsf(got - golden);
            float rel    = (fabsf(golden) > 1e-6f)
                         ? diff / fabsf(golden)
                         : (diff > 1e-6f ? 1.0f : 0.0f);
            if (diff > max_abs) max_abs = diff;
            if (rel  > max_rel) max_rel = rel;
            if (rel  > 0.05f) {
                mismatches++;
                if (mismatches <= 5)
                    cout << "  Mismatch t=" << t << " d=" << d
                         << ": got=" << got << " golden=" << golden
                         << " rel=" << rel*100 << "%\n";
            }
        }
    }

    cout << "\nResults after 32 tokens:\n";
    cout << "  Computed  Out[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << Out_hls[i] << (i<3?", ":"");
    cout << "]\n";
    cout << "  Golden    Out[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << Out_golden[i] << (i<3?", ":"");
    cout << "]\n\n";

    cout << "Max abs diff  : " << max_abs << "\n";
    cout << "Max rel error : " << max_rel * 100 << "%\n";

    if (mismatches == 0) {
        cout << "✓ PASS — all " << SEQ_LEN * D_MODEL << " outputs within 5% tolerance\n";
        return 0;
    } else {
        cout << "✗ FAIL — " << mismatches << " / " << SEQ_LEN * D_MODEL << " mismatches\n";
        return 1;
    }
}
