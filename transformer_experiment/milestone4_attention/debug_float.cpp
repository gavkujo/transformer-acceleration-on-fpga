/**
 * Simplified multi-head attention with float types for debugging
 */

#include <iostream>
#include <cmath>

// Simplified types for debugging
typedef signed char qkv_t_debug;
typedef float score_t_debug;
typedef float attn_t_debug;
typedef float acc_t_debug;
typedef float output_t_debug;

#define SEQ_LEN_DEBUG 32
#define D_HEAD_DEBUG 8
#define NUM_HEADS_DEBUG 4
#define D_MODEL_DEBUG 32

void compute_scores_head_debug(
    const qkv_t_debug* Q_head,      // [32, 8]
    const qkv_t_debug* K_head,      // [32, 8]
    score_t_debug* Scores           // [32, 32]
) {
    for (int i = 0; i < SEQ_LEN_DEBUG; i++) {
        for (int j = 0; j < SEQ_LEN_DEBUG; j++) {
            acc_t_debug acc = 0;
            
            // Dot product: Q_head[i,:] · K_head[j,:]
            for (int k = 0; k < D_HEAD_DEBUG; k++) {
                qkv_t_debug q_val = Q_head[i * D_HEAD_DEBUG + k];
                qkv_t_debug k_val = K_head[j * D_HEAD_DEBUG + k];  
                acc += q_val * k_val;
            }
            
            // Scale by 1/sqrt(d_head) = 1/sqrt(8) = 1/2.828
            Scores[i * SEQ_LEN_DEBUG + j] = acc / sqrt(8.0);
        }
    }
}

void softmax_2d_head_debug(
    const score_t_debug* Scores,    // [32, 32]
    attn_t_debug* Attention         // [32, 32]
) {
    for (int i = 0; i < SEQ_LEN_DEBUG; i++) {
        
        // Step 1: Find max value for numerical stability
        score_t_debug max_val = Scores[i * SEQ_LEN_DEBUG];
        for (int j = 1; j < SEQ_LEN_DEBUG; j++) {
            score_t_debug val = Scores[i * SEQ_LEN_DEBUG + j];
            if (val > max_val) {
                max_val = val;
            }
        }
        
        // Step 2: Compute exp(x - max) and sum
        score_t_debug sum_exp = 0;
        score_t_debug exp_vals[SEQ_LEN_DEBUG];
        
        for (int j = 0; j < SEQ_LEN_DEBUG; j++) {
            score_t_debug val = Scores[i * SEQ_LEN_DEBUG + j];
            score_t_debug shifted = val - max_val;
            score_t_debug exp_val = exp(shifted);  // Use real exp() function
            exp_vals[j] = exp_val;
            sum_exp += exp_val;
        }
        
        // Step 3: Normalize
        for (int j = 0; j < SEQ_LEN_DEBUG; j++) {
            Attention[i * SEQ_LEN_DEBUG + j] = exp_vals[j] / sum_exp;
        }
    }
}

void apply_attention_head_debug(
    const attn_t_debug* Attention,  // [32, 32]
    const qkv_t_debug* V_head,      // [32, 8] 
    output_t_debug* Out_head        // [32, 8]
) {
    for (int i = 0; i < SEQ_LEN_DEBUG; i++) {
        for (int j = 0; j < D_HEAD_DEBUG; j++) {
            output_t_debug acc = 0;
            
            // Weighted sum: Out_head[i,j] = Σ(k) Attention[i,k] * V_head[k,j]
            for (int k = 0; k < SEQ_LEN_DEBUG; k++) {
                attn_t_debug attn_weight = Attention[i * SEQ_LEN_DEBUG + k];
                qkv_t_debug v_val = V_head[k * D_HEAD_DEBUG + j];
                acc += attn_weight * v_val;
            }
            
            Out_head[i * D_HEAD_DEBUG + j] = acc;
        }
    }
}

void single_head_attention_debug(
    const qkv_t_debug* Q_head,      // [32, 8]
    const qkv_t_debug* K_head,      // [32, 8]
    const qkv_t_debug* V_head,      // [32, 8] 
    output_t_debug* Out_head        // [32, 8]
) {
    // Local buffers
    score_t_debug Scores[SEQ_LEN_DEBUG * SEQ_LEN_DEBUG];    // [32, 32] = 1024
    attn_t_debug Attention[SEQ_LEN_DEBUG * SEQ_LEN_DEBUG];  // [32, 32] = 1024
    
    // Three-stage pipeline
    compute_scores_head_debug(Q_head, K_head, Scores);
    softmax_2d_head_debug(Scores, Attention);
    apply_attention_head_debug(Attention, V_head, Out_head);
}

// Test function to debug exact computation
extern "C" void test_debug_head0() {
    // Test data (same as HLS input)
    qkv_t_debug Q_test[32*32], K_test[32*32], V_test[32*32];
    
    // Load the same test data (for now, use hardcoded values)
    Q_test[0] = 38; Q_test[1] = -13; Q_test[2] = 28; Q_test[3] = -50;
    K_test[0] = -9; K_test[1] = -35; K_test[2] = 49; K_test[3] = 58;
    V_test[0] = 22; V_test[1] = 28; V_test[2] = 17; V_test[3] = 30;
    
    // Extract head 0 (first 8 columns)
    qkv_t_debug Q_head[32*8], K_head[32*8], V_head[32*8];
    output_t_debug Out_head[32*8];
    
    // Simple extraction for head 0 (just copy first few elements for testing)
    for (int i = 0; i < 4; i++) {  // Just test first 4 elements
        Q_head[i] = Q_test[i];
        K_head[i] = K_test[i];
        V_head[i] = V_test[i];
    }
    
    // Run simplified attention computation
    single_head_attention_debug(Q_head, K_head, V_head, Out_head);
    
    std::cout << "Debug Float Computation:" << std::endl;
    std::cout << "Q_head[0:4] = [" << (int)Q_head[0] << ", " << (int)Q_head[1] << ", " << (int)Q_head[2] << ", " << (int)Q_head[3] << "]" << std::endl;
    std::cout << "Out_head[0:4] = [" << Out_head[0] << ", " << Out_head[1] << ", " << Out_head[2] << ", " << Out_head[3] << "]" << std::endl;
    std::cout << "Expected      = [28, -43, 3, -45]" << std::endl;
}