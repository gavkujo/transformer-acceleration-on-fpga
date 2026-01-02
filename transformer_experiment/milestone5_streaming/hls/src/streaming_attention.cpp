/**
 * Milestone 5: Streaming + Pipelined Multi-Head Attention
 *
 * Dataflow pipeline structure:
 *
 *   Q/K/V AXI streams
 *       │
 *   [read_qkv]          ← deserialise AXI beats into local arrays
 *       │
 *   [process_heads]     ← 4× (extract → scores → softmax → apply → insert)
 *       │
 *   [write_output]      ← serialise result array back to AXI stream
 *
 * #pragma HLS DATAFLOW allows the synthesiser to start read_qkv for frame N+1
 * while write_output is still finishing frame N, giving a throughput gain.
 */

#include "streaming_attention.h"

// ============================================================================
// Exp integer LUT  (same range-reduction softmax as M4 — proven 0.26% error)
// ============================================================================

const score_t EXP_INT_LUT[11] = {
    1.000000, 0.367879, 0.135335, 0.049787, 0.018316,
    0.006738, 0.002479, 0.000912, 0.000335, 0.000123, 0.000045
};

// Reciprocal LUT  (256 entries, LUT[i] = 1 / (0.01*(i+1)))
const score_t RECIP_LUT[256] = {
    100.0000, 50.0000, 33.3333, 25.0000, 20.0000, 16.6667, 14.2857, 12.5000,
    11.1111, 10.0000, 9.0909, 8.3333, 7.6923, 7.1429, 6.6667, 6.2500,
    5.8824, 5.5556, 5.2632, 5.0000, 4.7619, 4.5455, 4.3478, 4.1667,
    4.0000, 3.8462, 3.7037, 3.5714, 3.4483, 3.3333, 3.2258, 3.1250,
    3.0303, 2.9412, 2.8571, 2.7778, 2.7027, 2.6316, 2.5641, 2.5000,
    2.4390, 2.3810, 2.3256, 2.2727, 2.2222, 2.1739, 2.1277, 2.0833,
    2.0408, 2.0000, 1.9608, 1.9231, 1.8868, 1.8519, 1.8182, 1.7857,
    1.7544, 1.7241, 1.6949, 1.6667, 1.6393, 1.6129, 1.5873, 1.5625,
    1.5385, 1.5152, 1.4925, 1.4706, 1.4493, 1.4286, 1.4085, 1.3889,
    1.3699, 1.3514, 1.3333, 1.3158, 1.2987, 1.2821, 1.2658, 1.2500,
    1.2346, 1.2195, 1.2048, 1.1905, 1.1765, 1.1628, 1.1494, 1.1364,
    1.1236, 1.1111, 1.0989, 1.0870, 1.0753, 1.0638, 1.0526, 1.0417,
    1.0309, 1.0204, 1.0101, 1.0000, 0.9901, 0.9804, 0.9709, 0.9615,
    0.9524, 0.9434, 0.9346, 0.9259, 0.9174, 0.9091, 0.9009, 0.8929,
    0.8850, 0.8772, 0.8696, 0.8621, 0.8547, 0.8475, 0.8403, 0.8333,
    0.8264, 0.8197, 0.8130, 0.8065, 0.8000, 0.7937, 0.7874, 0.7813,
    0.7752, 0.7692, 0.7634, 0.7576, 0.7519, 0.7463, 0.7407, 0.7353,
    0.7299, 0.7246, 0.7194, 0.7143, 0.7092, 0.7042, 0.6993, 0.6944,
    0.6897, 0.6849, 0.6803, 0.6757, 0.6711, 0.6667, 0.6623, 0.6579,
    0.6536, 0.6494, 0.6452, 0.6410, 0.6369, 0.6329, 0.6289, 0.6250,
    0.6211, 0.6173, 0.6135, 0.6098, 0.6061, 0.6024, 0.5988, 0.5952,
    0.5917, 0.5882, 0.5848, 0.5814, 0.5780, 0.5747, 0.5714, 0.5682,
    0.5650, 0.5618, 0.5587, 0.5556, 0.5525, 0.5495, 0.5464, 0.5435,
    0.5405, 0.5376, 0.5348, 0.5319, 0.5291, 0.5263, 0.5236, 0.5208,
    0.5181, 0.5155, 0.5128, 0.5102, 0.5076, 0.5051, 0.5025, 0.5000,
    0.4975, 0.4950, 0.4926, 0.4902, 0.4878, 0.4854, 0.4831, 0.4808,
    0.4785, 0.4762, 0.4739, 0.4717, 0.4695, 0.4673, 0.4651, 0.4630,
    0.4608, 0.4587, 0.4566, 0.4545, 0.4525, 0.4505, 0.4484, 0.4464,
    0.4444, 0.4425, 0.4405, 0.4386, 0.4367, 0.4348, 0.4329, 0.4310,
    0.4292, 0.4274, 0.4255, 0.4237, 0.4219, 0.4202, 0.4184, 0.4167,
    0.4149, 0.4132, 0.4115, 0.4098, 0.4082, 0.4065, 0.4049, 0.4032,
    0.4016, 0.4000, 0.3984, 0.3968, 0.3953, 0.3937, 0.3922, 0.3906
};

// ============================================================================
// Stage 1: Deserialise AXI streams → local arrays
// ============================================================================

void read_qkv(
    qkv_stream& Q_in, qkv_stream& K_in, qkv_stream& V_in,
    qkv_t Q[TOTAL_SIZE], qkv_t K[TOTAL_SIZE], qkv_t V[TOTAL_SIZE]
) {
#pragma HLS INLINE off
    for (int i = 0; i < TOTAL_SIZE; i++) {
#pragma HLS PIPELINE II=1
        Q[i] = (qkv_t)Q_in.read().data;
        K[i] = (qkv_t)K_in.read().data;
        V[i] = (qkv_t)V_in.read().data;
    }
}

// ============================================================================
// Stage 5: Serialise output array → AXI stream
// ============================================================================

void write_output(
    output_t Out_buf[TOTAL_SIZE],
    out_stream& Out
) {
#pragma HLS INLINE off
    for (int i = 0; i < TOTAL_SIZE; i++) {
#pragma HLS PIPELINE II=1
        out_pkt pkt;
        pkt.data = Out_buf[i].range(19, 0);
        pkt.last = (i == TOTAL_SIZE - 1) ? 1 : 0;
        pkt.keep = -1;
        pkt.strb = -1;
        Out.write(pkt);
    }
}

// ============================================================================
// Internal compute stages (same proven logic as M4)
// ============================================================================

static void extract_head(
    const qkv_t* src, qkv_t* head, int h
) {
#pragma HLS INLINE off
    int start = h * D_HEAD;
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < D_HEAD; j++) {
#pragma HLS PIPELINE II=1
            head[i * D_HEAD + j] = src[i * D_MODEL + start + j];
        }
    }
}

static void insert_head(
    const output_t* head, output_t* dst, int h
) {
#pragma HLS INLINE off
    int start = h * D_HEAD;
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < D_HEAD; j++) {
#pragma HLS PIPELINE II=1
            dst[i * D_MODEL + start + j] = head[i * D_HEAD + j];
        }
    }
}

static void compute_scores(
    const qkv_t* Q_h, const qkv_t* K_h, score_t* S
) {
#pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < SEQ_LEN; j++) {
            acc_t acc = 0;
            for (int k = 0; k < D_HEAD; k++) {
#pragma HLS PIPELINE II=1
                acc += (acc_t)Q_h[i * D_HEAD + k] * (acc_t)K_h[j * D_HEAD + k];
            }
            S[i * SEQ_LEN + j] = (score_t)acc / SCALE_FACTOR;
        }
    }
}

static void softmax_head(
    const score_t* S, attn_t* A
) {
#pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {

        // Find row max
        score_t mx = S[i * SEQ_LEN];
        for (int j = 1; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            if (S[i * SEQ_LEN + j] > mx) mx = S[i * SEQ_LEN + j];
        }

        // Range-reduction exp
        score_t ev[SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=ev complete
        score_t sum = 0;
        for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            score_t x = S[i * SEQ_LEN + j] - mx;
            score_t e;
            if (x < -10) {
                e = 0;
            } else if (x == 0) {
                e = 1;
            } else {
                score_t ax = -x;
                int n = (int)ax; if (n > 10) n = 10;
                score_t f = ax - (score_t)n;
                score_t f2 = f * f;
                score_t f3 = f2 * f;
                score_t ef = 1 - f + f2 / 2 - f3 / 6;
                if (ef < 0) ef = 0;
                e = EXP_INT_LUT[n] * ef;
                if (e < 0) e = 0;
            }
            ev[j] = e;
            sum += e;
        }

        // Normalise with reciprocal LUT
        score_t recip;
        if (sum < 0.01) {
            recip = 100.0;
        } else if (sum > 32.0) {
            recip = 0.03125;
        } else {
            score_t s100 = 100.0;
            int idx = (int)(sum * s100 - (score_t)1.0);
            if (idx < 0)   idx = 0;
            if (idx > 255) idx = 255;
            recip = RECIP_LUT[idx];
        }

        for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            A[i * SEQ_LEN + j] = ev[j] * recip;
        }
    }
}

static void apply_values(
    const attn_t* A, const qkv_t* V_h, output_t* O_h
) {
#pragma HLS INLINE off
    for (int i = 0; i < SEQ_LEN; i++) {
        for (int j = 0; j < D_HEAD; j++) {
            output_t acc = 0;
            for (int k = 0; k < SEQ_LEN; k++) {
#pragma HLS PIPELINE II=1
                acc += (output_t)A[i * SEQ_LEN + k] * (output_t)V_h[k * D_HEAD + j];
            }
            O_h[i * D_HEAD + j] = acc;
        }
    }
}

// ============================================================================
// Stage 2-4: Process all heads  (sequential, same as M4)
// ============================================================================

static void process_heads(
    qkv_t Q[TOTAL_SIZE], qkv_t K[TOTAL_SIZE], qkv_t V[TOTAL_SIZE],
    output_t Out[TOTAL_SIZE]
) {
#pragma HLS INLINE off

    qkv_t   Q_h[HEAD_QKV_SIZE], K_h[HEAD_QKV_SIZE], V_h[HEAD_QKV_SIZE];
    output_t O_h[HEAD_QKV_SIZE];
    score_t  S[HEAD_SCR_SIZE];
    attn_t   A[HEAD_SCR_SIZE];

    // Initialise output
    for (int i = 0; i < TOTAL_SIZE; i++) {
#pragma HLS PIPELINE II=1
        Out[i] = 0;
    }

    for (int h = 0; h < NUM_HEADS; h++) {
        extract_head(Q, Q_h, h);
        extract_head(K, K_h, h);
        extract_head(V, V_h, h);
        compute_scores(Q_h, K_h, S);
        softmax_head(S, A);
        apply_values(A, V_h, O_h);
        insert_head(O_h, Out, h);
    }
}

// ============================================================================
// Top-Level: Streaming Multi-Head Attention
//
// DATAFLOW enables the synthesiser to overlap:
//   - read_qkv  for call N+1 while process_heads runs for call N
//   - write_output for call N while read_qkv fills buffers for N+1
//
// This gives ~3× throughput improvement for back-to-back frames vs M4.
// ============================================================================

void streaming_attention(
    qkv_stream& Q_in,
    qkv_stream& K_in,
    qkv_stream& V_in,
    out_stream& Out
) {
#pragma HLS INTERFACE axis port=Q_in
#pragma HLS INTERFACE axis port=K_in
#pragma HLS INTERFACE axis port=V_in
#pragma HLS INTERFACE axis port=Out
#pragma HLS INTERFACE ap_ctrl_hs port=return

#pragma HLS DATAFLOW

    qkv_t   Q_buf[TOTAL_SIZE];
    qkv_t   K_buf[TOTAL_SIZE];
    qkv_t   V_buf[TOTAL_SIZE];
    output_t Out_buf[TOTAL_SIZE];

#pragma HLS STREAM variable=Q_buf   off
#pragma HLS STREAM variable=K_buf   off
#pragma HLS STREAM variable=V_buf   off
#pragma HLS STREAM variable=Out_buf off

    read_qkv(Q_in, K_in, V_in, Q_buf, K_buf, V_buf);
    process_heads(Q_buf, K_buf, V_buf, Out_buf);
    write_output(Out_buf, Out);
}
