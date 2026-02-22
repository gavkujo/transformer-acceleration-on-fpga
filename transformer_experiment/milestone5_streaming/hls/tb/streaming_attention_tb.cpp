/**
 * Milestone 5: Streaming Attention Testbench
 *
 * Reuses the same test vectors as M4 multihead for apples-to-apples comparison.
 * Instead of passing array pointers, it pushes data through hls::stream objects.
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include "../src/streaming_attention.h"

using namespace std;

// Reuse M4 test vectors (same seed, same /3 scaling golden reference)
#define VECTORS_DIR "../../../../models/test_vectors_streaming/"

static qkv_t    Q_ref[TOTAL_SIZE];
static qkv_t    K_ref[TOTAL_SIZE];
static qkv_t    V_ref[TOTAL_SIZE];
static float    Out_golden[TOTAL_SIZE];
static float    Out_computed[TOTAL_SIZE];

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
// Helper: push one full matrix through a qkv_stream
// ============================================================================

void push_stream(qkv_stream& s, const qkv_t* data, int n) {
    for (int i = 0; i < n; i++) {
        qkv_pkt pkt;
        pkt.data = (ap_uint<8>)(data[i]);
        pkt.last = (i == n - 1) ? 1 : 0;
        pkt.keep = -1;
        pkt.strb = -1;
        s.write(pkt);
    }
}

// ============================================================================
// Helper: drain output stream
// ============================================================================

void drain_stream(out_stream& s, float* out, int n) {
    for (int i = 0; i < n; i++) {
        out_pkt pkt = s.read();
        // Reconstruct output_t from raw bits then cast to float
        output_t val;
        val.range(19, 0) = pkt.data;
        out[i] = (float)val;
    }
}

// ============================================================================
// Verify
// ============================================================================

bool verify(const float* computed, const float* golden, int n, float tol = 0.05f) {
    float max_abs = 0, max_rel = 0;
    int mismatches = 0;

    for (int i = 0; i < n; i++) {
        float diff = fabsf(computed[i] - golden[i]);
        float rel  = (fabsf(golden[i]) > 1e-6f) ? diff / fabsf(golden[i]) : (diff > 1e-6f ? 1.0f : 0.0f);
        if (diff > max_abs) max_abs = diff;
        if (rel  > max_rel) max_rel = rel;
        if (rel > tol) {
            mismatches++;
            if (mismatches <= 5) {
                int r = i / D_MODEL, c = i % D_MODEL;
                cout << "  Mismatch [" << r << "," << c << "]: got=" << computed[i]
                     << " golden=" << golden[i] << " rel=" << rel*100 << "%\n";
            }
        }
    }
    cout << "Max abs diff: " << max_abs << "\n";
    cout << "Max rel error: " << max_rel * 100 << "%\n";
    if (mismatches == 0) {
        cout << "✓ PASS — all " << n << " elements within " << tol*100 << "% tolerance\n";
        return true;
    }
    cout << "✗ FAIL — " << mismatches << "/" << n << " mismatches\n";
    return false;
}

// ============================================================================
// main
// ============================================================================

int main() {
    cout << "================================================\n";
    cout << "  Milestone 5: Streaming Attention Testbench\n";
    cout << "================================================\n";
    cout << "SEQ=" << SEQ_LEN << "  D_MODEL=" << D_MODEL
         << "  HEADS=" << NUM_HEADS << "  D_HEAD=" << D_HEAD << "\n\n";

    // Load vectors
    if (!load_int8 (VECTORS_DIR "Q_32x32_multihead.dat",              Q_ref,   TOTAL_SIZE)) return 1;
    if (!load_int8 (VECTORS_DIR "K_32x32_multihead.dat",              K_ref,   TOTAL_SIZE)) return 1;
    if (!load_int8 (VECTORS_DIR "V_32x32_multihead.dat",              V_ref,   TOTAL_SIZE)) return 1;
    if (!load_float(VECTORS_DIR "output_golden_32x32_multihead.dat",  Out_golden, TOTAL_SIZE)) return 1;
    cout << "✓ Test vectors loaded\n\n";

    // Print sample input
    cout << "Q[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << (int)Q_ref[i] << (i<3?", ":"");
    cout << "]\n";
    cout << "Expected output[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << Out_golden[i] << (i<3?", ":"");
    cout << "]\n\n";

    // Build input streams
    qkv_stream Q_s("Q_stream"), K_s("K_stream"), V_s("V_stream");
    out_stream  O_s("Out_stream");

    push_stream(Q_s, Q_ref, TOTAL_SIZE);
    push_stream(K_s, K_ref, TOTAL_SIZE);
    push_stream(V_s, V_ref, TOTAL_SIZE);

    // Run DUT
    cout << "Running streaming_attention...\n";
    streaming_attention(Q_s, K_s, V_s, O_s);
    cout << "✓ Done\n\n";

    // Drain output
    drain_stream(O_s, Out_computed, TOTAL_SIZE);

    cout << "Computed output[0,0:4] = [";
    for (int i = 0; i < 4; i++) cout << Out_computed[i] << (i<3?", ":"");
    cout << "]\n\n";

    // Verify
    cout << "Verifying...\n";
    bool ok = verify(Out_computed, Out_golden, TOTAL_SIZE);

    return ok ? 0 : 1;
}
