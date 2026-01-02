/**
 * Milestone 5: Streaming + Pipelined Multi-Head Attention
 *
 * Key changes vs M4:
 *   - AXI4-Stream I/O (hls::stream) instead of m_axi memory-mapped ports
 *   - HLS DATAFLOW pragma: read → compute_scores → softmax → apply_values → write
 *     runs as overlapping pipeline stages across successive invocations
 *   - Throughput improves because the PS can stream the next frame while the
 *     FPGA is still writing the current one
 */

#ifndef STREAMING_ATTENTION_H
#define STREAMING_ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>

// ============================================================================
// Configuration
// ============================================================================

#define SEQ_LEN    32
#define D_MODEL    32
#define NUM_HEADS   4
#define D_HEAD      8
#define SCALE_FACTOR 3

// Derived sizes
#define TOTAL_SIZE    (SEQ_LEN * D_MODEL)   // 1024
#define HEAD_QKV_SIZE (SEQ_LEN * D_HEAD)    // 256
#define HEAD_SCR_SIZE (SEQ_LEN * SEQ_LEN)   // 1024

// ============================================================================
// Fixed-Point Types  (same widened types proven correct in M4)
// ============================================================================

typedef ap_int<8>          qkv_t;     // INT8 input
typedef ap_fixed<32, 18>   acc_t;     // dot-product accumulator
typedef ap_fixed<28, 16>   score_t;   // scaled score / exp value
typedef ap_fixed<16,  2>   attn_t;    // attention weight [0,1]
typedef ap_fixed<20, 10>   output_t;  // final output

// ============================================================================
// AXI4-Stream Packet Types
//   ap_axiu<W, U, TI, TD>  →  W-bit data, U-bit user, TI-bit id, TD-bit dest
//   last=1 on final beat of each matrix transfer
// ============================================================================

typedef ap_axiu<8,  1, 1, 1>  qkv_pkt;   // one INT8 sample
typedef ap_axiu<20, 1, 1, 1>  out_pkt;   // one output_t sample (20-bit fixed)

// Convenient stream aliases
typedef hls::stream<qkv_pkt>  qkv_stream;
typedef hls::stream<out_pkt>  out_stream;

// ============================================================================
// Function Declarations
// ============================================================================

// Top-level streaming multi-head attention
void streaming_attention(
    qkv_stream& Q_in,
    qkv_stream& K_in,
    qkv_stream& V_in,
    out_stream& Out
);

// Internal dataflow stages
void read_qkv(
    qkv_stream& Q_in, qkv_stream& K_in, qkv_stream& V_in,
    qkv_t Q[TOTAL_SIZE], qkv_t K[TOTAL_SIZE], qkv_t V[TOTAL_SIZE]
);

void write_output(
    output_t Out_buf[TOTAL_SIZE],
    out_stream& Out
);

#endif // STREAMING_ATTENTION_H
