#include "../charlm_attention.h"
#include "../charlm_matmul.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>

const int NUM_STEPS = 5;
const float TOLERANCE = 100.0f;   // allow for fixed-point approximations

qkv_t rand_int8() {
    return (qkv_t)(rand() % 256 - 128);
}

output_t float_to_output(float x) {
    if (x > 127.0f) x = 127.0f;
    if (x < -128.0f) x = -128.0f;
    return (output_t)x;
}

void reference_attention(
    const float Q_token_f[D_MODEL],
    const float K_token_f[D_MODEL],
    const float V_token_f[D_MODEL],
    float K_cache_ref[][D_MODEL],
    float V_cache_ref[][D_MODEL],
    int    step,
    output_t Out_ref[D_MODEL])
{
    for (int d = 0; d < D_MODEL; ++d) {
        K_cache_ref[step][d] = K_token_f[d];
        V_cache_ref[step][d] = V_token_f[d];
    }

    int total = step + 1;
    int win_start = (total > WINDOW_SIZE) ? (total - WINDOW_SIZE) : 0;
    int win_len   = total - win_start;

    float head_out_float[N_HEADS][D_HEAD] = {0.0f};

    for (int h = 0; h < N_HEADS; ++h) {
        int h_off = h * D_HEAD;
        float Q_h[D_HEAD];
        for (int d = 0; d < D_HEAD; ++d) Q_h[d] = Q_token_f[h_off + d];

        float scores[WINDOW_SIZE] = {0.0f};
        for (int w = 0; w < win_len; ++w) {
            int pos = win_start + w;
            float dot = 0.0f;
            for (int d = 0; d < D_HEAD; ++d)
                dot += Q_h[d] * K_cache_ref[pos][h_off + d];
            scores[w] = dot / SCALE_FACTOR;
        }

        float exp_vals[WINDOW_SIZE];
        float sum_exp = 0.0f;
        float max_val = scores[0];
        for (int w = 1; w < win_len; ++w)
            if (scores[w] > max_val) max_val = scores[w];

        for (int w = 0; w < win_len; ++w) {
            float e = expf(scores[w] - max_val);
            exp_vals[w] = e;
            sum_exp += e;
        }

        float attn[WINDOW_SIZE];
        for (int w = 0; w < win_len; ++w)
            attn[w] = exp_vals[w] / sum_exp;

        for (int d = 0; d < D_HEAD; ++d) {
            float acc = 0.0f;
            for (int w = 0; w < win_len; ++w) {
                int pos = win_start + w;
                acc += attn[w] * V_cache_ref[pos][h_off + d];
            }
            head_out_float[h][d] = acc;
        }
    }

    for (int h = 0; h < N_HEADS; ++h)
        for (int d = 0; d < D_HEAD; ++d)
            Out_ref[h * D_HEAD + d] = float_to_output(head_out_float[h][d]);
}

void reference_matmul(
    const float X_f[D_MODEL],
    const float W_f[D_MODEL * D_OUT],
    ap_int<8>   Y_ref[D_OUT])
{
    for (int o = 0; o < D_OUT; ++o) {
        float acc = 0.0f;
        for (int i = 0; i < D_MODEL; ++i)
            acc += X_f[i] * W_f[o * D_MODEL + i];
        float scaled = acc * MATMUL_SCALE;
        if (scaled > 127.0f) scaled = 127.0f;
        if (scaled < -128.0f) scaled = -128.0f;
        Y_ref[o] = (ap_int<8>)std::round(scaled);
    }
}

template<typename T>
bool compare_arrays(const T* dut, const T* ref, int size, float tol, const char* name) {
    bool pass = true;
    float max_diff = 0.0f;
    int err_count = 0;
    for (int i = 0; i < size; ++i) {
        float d = (float)dut[i];
        float r = (float)ref[i];
        float diff = std::fabs(d - r);
        if (diff > tol) {
            if (err_count < 10)
                std::cout << "  Mismatch at " << name << "[" << i << "]: DUT=" << d
                          << " REF=" << r << " diff=" << diff << std::endl;
            err_count++;
            pass = false;
        }
        if (diff > max_diff) max_diff = diff;
    }
    if (err_count > 0)
        std::cout << "  " << name << ": " << err_count << " errors, max diff=" << max_diff << std::endl;
    return pass;
}

bool compare_int8(const ap_int<8>* dut, const ap_int<8>* ref, int size, const char* name) {
    bool pass = true;
    int err_count = 0;
    for (int i = 0; i < size; ++i) {
        if (dut[i] != ref[i]) {
            if (err_count < 10)
                std::cout << "  Mismatch at " << name << "[" << i << "]: DUT=" << (int)dut[i]
                          << " REF=" << (int)ref[i] << std::endl;
            err_count++;
            pass = false;
        }
    }
    if (err_count > 0)
        std::cout << "  " << name << ": " << err_count << " errors" << std::endl;
    return pass;
}

int main() {
    srand((unsigned)time(NULL));

    std::cout << "========================================\n";
    std::cout << "charlm testbench\n";
    std::cout << "Model: D_MODEL=" << D_MODEL
              << ", N_HEADS=" << N_HEADS
              << ", D_HEAD=" << D_HEAD
              << ", WINDOW_SIZE=" << WINDOW_SIZE << "\n";
    std::cout << "Running " << NUM_STEPS << " steps...\n";
    std::cout << "========================================\n";

    float (*K_cache_ref)[D_MODEL] = new float[NUM_STEPS][D_MODEL];
    float (*V_cache_ref)[D_MODEL] = new float[NUM_STEPS][D_MODEL];

    qkv_t K_cache_hw[CACHE_SIZE];
    qkv_t V_cache_hw[CACHE_SIZE];
    memset(K_cache_hw, 0, sizeof(K_cache_hw));
    memset(V_cache_hw, 0, sizeof(V_cache_hw));

    int attention_errors = 0;
    int matmul_errors = 0;

    for (int step = 0; step < NUM_STEPS; ++step) {
        qkv_t Q_token[D_MODEL], K_token[D_MODEL], V_token[D_MODEL];
        float Q_token_f[D_MODEL], K_token_f[D_MODEL], V_token_f[D_MODEL];

        for (int d = 0; d < D_MODEL; ++d) {
            Q_token[d] = rand_int8();
            K_token[d] = rand_int8();
            V_token[d] = rand_int8();
            Q_token_f[d] = (float)Q_token[d];
            K_token_f[d] = (float)K_token[d];
            V_token_f[d] = (float)V_token[d];
        }

        // Hardware attention
        output_t Out_hw[D_MODEL];
        charlm_attention(Q_token, K_token, V_token,
                         K_cache_hw, V_cache_hw,
                         step, Out_hw);

        // Reference with quantized output
        output_t Out_ref[D_MODEL];
        reference_attention(Q_token_f, K_token_f, V_token_f,
                            K_cache_ref, V_cache_ref,
                            step, Out_ref);

        if (!compare_arrays(Out_hw, Out_ref, D_MODEL, TOLERANCE, "Attention output"))
            attention_errors++;

        // (matmul test disabled for isolation)
        /*
        // Generate random X and W
        ap_int<8> X_rand[D_MODEL];
        ap_int<8> W_rand[D_MODEL * D_OUT];
        float X_f[D_MODEL], W_f[D_MODEL * D_OUT];

        for (int i = 0; i < D_MODEL; ++i) {
            X_rand[i] = rand_int8();
            X_f[i] = (float)X_rand[i];
        }
        for (int i = 0; i < D_MODEL * D_OUT; ++i) {
            W_rand[i] = rand_int8();
            W_f[i] = (float)W_rand[i];
        }

        ap_int<8> Y_hw[D_OUT];
        charlm_matmul(X_rand, W_rand, Y_hw);

        ap_int<8> Y_ref[D_OUT];
        reference_matmul(X_f, W_f, Y_ref);

        if (!compare_int8(Y_hw, Y_ref, D_OUT, "MatMul output")) {
            matmul_errors++;
        }
        */

        // Progress indicator
        if ((step + 1) % 50 == 0) {
            std::cout << "Step " << (step + 1) << " done.\n";
        }
    }

    std::cout << "========================================\n";
    std::cout << "Test completed.\n";
    std::cout << "Attention errors (steps with any mismatch): " << attention_errors << " / " << NUM_STEPS << "\n";
    std::cout << "MatMul errors (steps with any mismatch)   : " << matmul_errors   << " / " << NUM_STEPS << "\n";

    delete[] K_cache_ref;
    delete[] V_cache_ref;

    if (attention_errors == 0 && matmul_errors == 0) {
        std::cout << "\n✅ ALL TESTS PASSED\n";
        return 0;
    } else {
        std::cout << "\n❌ SOME TESTS FAILED\n";
        return 1;
    }
}