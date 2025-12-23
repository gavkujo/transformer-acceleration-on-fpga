/**  
 * Simplified Multi-Head Attention - Head 0 Only
 * For debugging purposes
 */

#include "multihead_attention.h"

void multihead_attention_head0_only(
    const qkv_t* Q,           // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* K,           // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* V,           // [SEQ_LEN, D_MODEL] = [32, 32]
    output_t* Out             // [SEQ_LEN, D_MODEL] = [32, 32]
) {
    // AXI interfaces (same as full version)
#pragma HLS INTERFACE m_axi port=Q offset=slave bundle=gmem0 depth=1024
#pragma HLS INTERFACE m_axi port=K offset=slave bundle=gmem1 depth=1024
#pragma HLS INTERFACE m_axi port=V offset=slave bundle=gmem2 depth=1024 
#pragma HLS INTERFACE m_axi port=Out offset=slave bundle=gmem3 depth=1024
    
#pragma HLS INTERFACE s_axilite port=Q bundle=control
#pragma HLS INTERFACE s_axilite port=K bundle=control
#pragma HLS INTERFACE s_axilite port=V bundle=control
#pragma HLS INTERFACE s_axilite port=Out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Initialize output to zero (this might be the missing piece!)
    init_output: for (int i = 0; i < TOTAL_QKV_SIZE; i++) {
#pragma HLS PIPELINE II=1
        Out[i] = 0;  
    }
    
    // Local buffers for head processing
    qkv_t Q_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements  
    qkv_t K_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements
    qkv_t V_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements
    output_t Out_head[HEAD_QKV_SIZE]; // [32, 8] = 256 elements
    
    // Process ONLY head 0 for debugging
    int h = 0;
    
    // Extract head 0 from Q, K, V
    extract_head(Q, Q_head, h);
    extract_head(K, K_head, h);  
    extract_head(V, V_head, h);
    
    // Run attention on head 0
    single_head_attention(Q_head, K_head, V_head, Out_head);
    
    // Insert head 0 results into columns 0-7 (leave rest as zeros)
    insert_head(Out_head, Out, h);
}