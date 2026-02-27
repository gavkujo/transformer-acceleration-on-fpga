# basic_charlm — BPE Transformer on AMD Kria KR260 FPGA

A single-layer BPE transformer language model with hardware acceleration on the
AMD Kria KR260 using Vitis HLS + Vivado + PYNQ.  The design offloads all matrix
multiplications and attention to the FPGA programmable logic (PL), while the
ARM Cortex-A53 processing system (PS) handles embedding lookup, residual
additions, and the final language-model head projection.

---

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Model Architecture](#model-architecture)
3. [Quantisation Scheme](#quantisation-scheme)
4. [HLS IP Designs](#hls-ip-designs)
   - [charlm_attention](#charlm_attention)
   - [charlm_matmul (BRAM version)](#charlm_matmul-bram-version)
5. [Vivado Block Design](#vivado-block-design)
6. [Performance Analysis & Design Decisions](#performance-analysis--design-decisions)
7. [Build Flow](#build-flow)
8. [Deployment](#deployment)
9. [File Reference](#file-reference)
10. [Known Limitations & Future Work](#known-limitations--future-work)

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────┐
│                   AMD Kria KR260                       │
│                                                        │
│  Processing System (ARM Cortex-A53)                    │
│  ┌─────────────────────────────┐                       │
│  │  PYNQ Python runtime        │                       │
│  │  driver.py + inference_ui.py│                       │
│  │                             │                       │
│  │  • BPE tokenizer            │  AXI-Lite (ctrl)      │
│  │  • embed_table lookup       │────────────────────┐  │
│  │  • residual add (fp32)      │  AXI HP0 (data DMA)│  │
│  │  • lm_head @ W.T (numpy)    │────────────────────┼──┤
│  │  • top-k sampling           │                    │  │
│  └─────────────────────────────┘                    │  │
│                                                     │  │
│  Programmable Logic (PL)                            │  │
│  ┌──────────────────────────────────────────────┐   │  │
│  │ charlm_attention_0                           │   │  │
│  │  INT8 QKV → 8-head attention → ap_fixed<16,8>│◄──┘  │
│  │  KV cache (circular, 64 tokens × 256 dim)    │      │
│  ├──────────────────────────────────────────────┤      │
│  │ charlm_matmul_{wq,wk,wv,wo,w1lo,w1hi,w2lo,w2hi}│   │
│  │  8 independent INT8 GEMV cores               │      │
│  │  Each owns 256×256 INT8 weight in BRAM       │      │
│  │  Per-token DDR cost: 512 B each (X+Y only)   │      │
│  └──────────────────────────────────────────────┘      │
└────────────────────────────────────────────────────────┘
```

### Per-token data flow

```
token_id
   │
   ▼ embed_table[token_id]                              (PS, numpy)
   x [256 × fp32]
   │
   ├─► charlm_matmul_wq → Q [256 × int8]               (PL)
   ├─► charlm_matmul_wk → K [256 × int8]               (PL)
   └─► charlm_matmul_wv → V [256 × int8]               (PL)
               │
               ▼
        charlm_attention_0                              (PL)
          (KV cache update + 8-head self-attention)
               │
         attn_out [256 × fp32]   (int16 → ÷256)
               │
   ┌───────────┘
   ▼
  + x  (residual)
   │
   ├─► charlm_matmul_wo → WO_out                        (PL)
   └──────────────────── + WO_out  (residual)
              x_res [256 × fp32]
               │
               ├─► charlm_matmul_w1lo ┐
               └─► charlm_matmul_w1hi ┘ → concat → ReLU → h [512 × fp32]  (PL+PS)
               │
               ├─► charlm_matmul_w2lo ┐                (PL)
               └─► charlm_matmul_w2hi ┘ → sum → ffn_out [256 × fp32]
               │
               + x_res  (residual)                      (PS)
               │
               ▼
        lm_head @ W.T → logits [1024 × fp32]            (PS, numpy)
               │
               ▼
          top-k sample → next token_id
```

---

## Model Architecture

| Hyperparameter | Value | Notes |
|---|---|---|
| `D_MODEL` | 256 | Embedding & hidden dimension |
| `N_HEADS` | 8 | Multi-head attention heads |
| `D_HEAD` | 32 | Per-head dimension (D_MODEL / N_HEADS) |
| `FFN_DIM` | 512 | Feed-forward inner dimension |
| `WINDOW_SIZE` | 64 | Causal attention window (KV cache entries) |
| `VOCAB_SIZE` | 1024 | BPE subword vocabulary |
| Layers | 1 | Single transformer block |
| Tokenizer | SentencePiece BPE | Trained on text corpus, `data/bpe_spm.model` |

The model is a standard decoder-only transformer trained with
`pytorch/train.py` using:
- `nn.Embedding(1024, 256)` → `nn.MultiheadAttention(256, 8)` →
  `nn.Linear(256, 512)` → `nn.Linear(512, 256)` → `nn.Linear(256, 1024)` (lm_head)
- Causal masking with a sliding window of 64 tokens
- AdamW optimiser, BPE token-level cross-entropy loss

---

## Quantisation Scheme

All weights are quantised symmetrically in `pytorch/quantize.py`:

```
scale = max(|W|) / 127
W_int8 = round(W / scale).clip(-128, 127)
```

This is **per-tensor INT8 symmetric** quantisation (no zero-point).
The scale is saved as `{name}_scale.npy` alongside `{name}_int8.npy`.

### Dequantisation at runtime

The HLS `charlm_matmul` kernel applies `MATMUL_SCALE = 0.1` internally to
prevent accumulator overflow before casting back to INT8 output:

```
acc = sum(X_int8[k] * W_int8[k])    # up to 256 × 127 × 127 ≈ 4M, fits int32
Y_int8 = clip(round(acc * 0.1), -128, 127)
```

The Python driver recovers float32:

```python
Y_f32 = Y_int8 * sx * sw * 10.0
# sx = per-token input scale (abs_max / 127, computed fresh each call)
# sw = per-tensor weight scale saved during quantize.py
# × 10 cancels the × 0.1 baked into the HLS kernel
```

### Weights quantised

| Name | Shape | Flat size | HLS handling |
|---|---|---|---|
| `embed_table` | 1024 × 256 | 256 KB | PS numpy only |
| `WQ`, `WK`, `WV`, `WO` | 256 × 256 | 64 KB each | One HLS instance each |
| `W1` | 512 × 256 | 128 KB | Two instances: w1lo [0:256,:], w1hi [256:512,:] |
| `W2` | 256 × 512 | 128 KB | Two instances: w2lo [:,0:256], w2hi [:,256:512] |
| `lm_head` | 1024 × 256 | 256 KB | PS numpy only (exceeds BRAM budget) |

---

## HLS IP Designs

### `charlm_attention`

**Files**: `hls/charlm_attention.h`, `hls/charlm_attention.cpp`

INT8 multi-head self-attention with a hardware KV cache.  Implements the
autoregressive forward pass for **one token at a time**.

#### Interface

| Port | Type | Dir | Description |
|---|---|---|---|
| `Q_token` | `int8[256]` | in | Query projection for current token |
| `K_token` | `int8[256]` | in | Key projection (written to cache) |
| `V_token` | `int8[256]` | in | Value projection (written to cache) |
| `K_cache` | `int8[16384]` | in/out | Circular key cache (64 × 256) |
| `V_cache` | `int8[16384]` | in/out | Circular value cache (64 × 256) |
| `cache_len` | `int32` | in | Total tokens seen so far |
| `Out` | `ap_fixed<16,8>[256]` | out | Attention output (stored as int16) |

#### Algorithm

1. Write `K_token` and `V_token` to cache at position `cache_len % WINDOW_SIZE`.
2. For each head `h = 0..7`:
   - Compute dot products `score[w] = Q[h·D_HEAD:] · K_cache[w,h·D_HEAD:] / SCALE_FACTOR`
     for all window entries `w`.
   - Apply causal softmax using an LUT-based exp approximation
     (avoids hardware division and FP operations).
   - Weighted sum of V gives head output.
3. `SCALE_FACTOR = 6 ≈ sqrt(32)` applied as integer division to the score.
4. Output type `ap_fixed<16,8>` gives 8 fractional bits → driver divides by `256.0`.

#### Key HLS pragmas

- `#pragma HLS PIPELINE` on inner score-accumulation and weighted-sum loops (II=1).
- LUT-based `exp` (11 entries + linear interpolation) and reciprocal LUT
  avoid division hardware.
- KV cache lives in DDR (32 KB per cache) — no BRAM needed.
- 6 independent `m_axi` bundles for Q/K/V/K\_cache/V\_cache/Out maximise burst bandwidth.

---

### `charlm_matmul` (BRAM version)

**Files**: `hls/charlm_matmul.h`, `hls/charlm_matmul.cpp`

Dual-mode INT8 GEMV where the weight matrix is permanently resident in
on-chip BRAM after a one-time LOAD operation.

#### Interface

| Port | Type | Dir | Description |
|---|---|---|---|
| `X` | `int8[256]` | in | Input vector (COMPUTE mode) |
| `W_load` | `int8[65536]` | in | Weight matrix from DDR (LOAD mode only) |
| `Y` | `int8[256]` | out | Output vector (COMPUTE mode) |
| `mode` | `int32` | in | `0` = COMPUTE, `1` = LOAD |

`X` and `W_load` share `bundle=gmem0` — same physical m_axi port, separate
AXI-Lite address registers.

#### LOAD mode (once at overlay startup per instance)

```
W_bram[0 .. D_OUT*D_MODEL) = W_load[...]   // 64 KB burst read from DDR
```

Static BRAM declaration:
```cpp
static ap_int<8> W_bram[D_OUT * D_MODEL];
#pragma HLS BIND_STORAGE variable=W_bram type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=W_bram cyclic factor=8 dim=1
```

#### COMPUTE mode (every token)

```
X_local[k] = X[k]                        // 256-byte burst DDR → local BRAM
for i in 0..D_OUT:
    acc = 0
    for k in 0..D_MODEL (UNROLL×8):      // 8 MACs/cycle thanks to array partition
        acc += X_local[k] * W_bram[i*D_MODEL + k]
    Y[i] = clip(round(acc * MATMUL_SCALE), -128, 127)
```

Per-token AXI traffic: **512 bytes** (256 B X in + 256 B Y out), vs 64 KB
when W was read from DDR on every call.

#### BRAM resource usage

| Instance | Weight | Tile | BRAM |
|---|---|---|---|
| `charlm_matmul_wq` | WQ | 256 × 256 | 64 KB |
| `charlm_matmul_wk` | WK | 256 × 256 | 64 KB |
| `charlm_matmul_wv` | WV | 256 × 256 | 64 KB |
| `charlm_matmul_wo` | WO | 256 × 256 | 64 KB |
| `charlm_matmul_w1lo` | W1[0:256,:] | 256 × 256 | 64 KB |
| `charlm_matmul_w1hi` | W1[256:512,:] | 256 × 256 | 64 KB |
| `charlm_matmul_w2lo` | W2[:,0:256] | 256 × 256 | 64 KB |
| `charlm_matmul_w2hi` | W2[:,256:512] | 256 × 256 | 64 KB |
| **Total** | | | **512 KB** |

XCK26 has ~648 KB total BRAM.  The 8 instances consume ≈79%, leaving ~136 KB
for routing overhead.  `lm_head` (256 KB for 4 tiles) would exceed this
remaining budget, so it stays numpy.

---

## Vivado Block Design

**File**: `hw_design/build_design.tcl`

```
PS (Zynq UltraScale+ MPSoC)
  M_AXI_HPM0_FPD ──► axi_interconnect_0 (1 SI → 9 MI)
                        M00 → charlm_matmul_wq   /s_axi_control @ 0xA000_1000
                        M01 → charlm_matmul_wk   /s_axi_control @ 0xA000_2000
                        M02 → charlm_matmul_wv   /s_axi_control @ 0xA000_3000
                        M03 → charlm_matmul_wo   /s_axi_control @ 0xA000_4000
                        M04 → charlm_matmul_w1lo /s_axi_control @ 0xA000_5000
                        M05 → charlm_matmul_w1hi /s_axi_control @ 0xA000_6000
                        M06 → charlm_matmul_w2lo /s_axi_control @ 0xA000_7000
                        M07 → charlm_matmul_w2hi /s_axi_control @ 0xA000_8000
                        M08 → charlm_attention_0 /s_axi_control @ 0xA000_0000

  S_AXI_HP0_FPD  ◄── smartconnect_0 (22 SI → 1 MI)
                        S00..S05 ← charlm_attention_0  gmem0..5
                        S06..S07 ← charlm_matmul_wq    gmem0, gmem1
                        S08..S09 ← charlm_matmul_wk    gmem0, gmem1
                        S10..S11 ← charlm_matmul_wv    gmem0, gmem1
                        S12..S13 ← charlm_matmul_wo    gmem0, gmem1
                        S14..S15 ← charlm_matmul_w1lo  gmem0, gmem1
                        S16..S17 ← charlm_matmul_w1hi  gmem0, gmem1
                        S18..S19 ← charlm_matmul_w2lo  gmem0, gmem1
                        S20..S21 ← charlm_matmul_w2hi  gmem0, gmem1
```

All IPs share `pl_clk0` at 100 MHz.  `proc_sys_reset_0` drives all
`ap_rst_n` and AXI interconnect resets.

---

## Performance Analysis & Design Decisions

### Why offload matmuls to FPGA?

A single transformer layer computes these operations per token:

| Operation | Mult-adds | Fraction |
|---|---|---|
| QKV projections (3 × MV 256×256) | 196,608 | ~47% |
| WO projection (MV 256×256) | 65,536 | ~16% |
| FFN W1 + W2 (2 × MV 256×512) | 131,072 + 131,072 | ~31% |
| Attention window (64 tokens, 8 heads) | ~33,000 | ~6% |

Attention is only ~6% of total compute.  Offloading attention alone (first
deployment attempt) gave <2% speedup — pure Amdahl's Law.

### Iteration history

| Iteration | What ran on PL | FPGA speedup vs CPU |
|---|---|---|
| 1 | Attention only | ~1.01× (negligible) |
| 2 | Attention + matmul (W from DDR each token) | ~0.15× (5× **slower**) |
| 3 | Attention + matmul (BRAM weights, current) | ~3–10× expected |

**Iteration 2 failure analysis:**
- FPGA reads W from DDR: 64 KB × 8 calls / HP0 throughput (~2 GB/s) ≈ 256 µs overhead/token
- ARM numpy: W is in L2 cache (512 KB) after first access → ~50 µs/token total
- FPGA was ~5× slower due to DDR bandwidth, not computation

**Iteration 3 fix:**
- LOAD phase (once): 8 × 64 KB = 512 KB → BRAM (one AXI burst at startup)
- COMPUTE phase: 8 × 512 B = 4 KB DDR per token
- 4 KB at HP0 bandwidth → ~2 µs data overhead vs ~50 µs ARM

### W2 column-split design

W2 has shape (256 output, 512 input).  To keep each tile at 256×256 INT8:

- `w2lo` receives `x_f32[0:256]`, computes `W2[:,0:256] @ x_lo` → partial Y [256]
- `w2hi` receives `x_f32[256:512]`, computes `W2[:,256:512] @ x_hi` → partial Y [256]
- Driver adds partial results in float32: `Y = Y_lo + Y_hi`

Each half is independently quantised from its own `abs_max`.  This introduces
slight quantisation error vs. joint scaling, but avoids cross-tile data
dependency and keeps tile shapes uniform.

---

## Build Flow

### 1. Train the model

```bash
cd pytorch
python train.py          # ~1–2h on GPU; saves best.pth / fp16.pth
```

### 2. Quantise weights to INT8

```bash
python quantize.py       # writes weights/{name}_int8.npy + {name}_scale.npy
python export_weights.py # optional: writes float32 .npy for software fallback
```

### 3. Synthesise HLS IPs

```bash
cd ../hls

# Run after any C++ source change:
vitis_hls -f build_matmul.tcl

# Copy exported IP to Vivado ip_repo:
cp -r charlm_attention_hls_tb/solution1/impl/ip/  ../hw_design/ip_repo/attention_ip/
cp -r charlm_matmul_prj/solution1/impl/ip/        ../hw_design/ip_repo/matmul_ip/
```

> After the BRAM redesign of `charlm_matmul`, always **re-synthesise** before
> rebuilding the bitstream.  Verify AXI-Lite register offsets in
> `charlm_matmul_prj/solution1/syn/report/csynth.rpt` match the `MM_*_REG`
> constants in `hw_design/driver.py` (look for "AXI-Lite Adapter" in the report).

### 4. Build Vivado bitstream (~30–45 min)

```bash
cd ../hw_design
vivado -mode batch -source build_design.tcl
# Outputs: transformer_kr260.bit, transformer_kr260.hwh
```

### 5. Review synthesis results

```bash
cat kr260_transformer/utilization.txt    # BRAM usage should be ~79%
cat kr260_transformer/timing_summary.txt # WNS must be ≥ 0
```

---

## Deployment

### Board details

| Item | Value |
|---|---|
| Board | AMD Kria KR260 |
| SoC part | `xck26-sfvc784-2LV-c` |
| OS | PYNQ Ubuntu 22.04 |
| PYNQ venv | `/usr/local/share/pynq-venv/` |
| Board IP | `ubuntu@192.168.50.108` |
| Working dir | `~/Desktop/transformer_demo/` |

### Copy files to KR260

```bash
BOARD=ubuntu@192.168.50.108
DEMO=~/Desktop/transformer_demo

scp hw_design/transformer_kr260.bit  $BOARD:$DEMO/
scp hw_design/transformer_kr260.hwh  $BOARD:$DEMO/
scp hw_design/driver.py              $BOARD:$DEMO/
scp hw_design/inference_ui.py        $BOARD:$DEMO/
scp data/bpe_spm.model               $BOARD:$DEMO/
scp -r weights/                      $BOARD:$DEMO/
```

### Run CLI inference

```bash
# On KR260:
sudo bash -l -c "/usr/local/share/pynq-venv/bin/python \
    ~/Desktop/transformer_demo/driver.py \
    --bitstream ~/Desktop/transformer_demo/transformer_kr260.bit \
    --prompt 'The future of artificial intelligence' \
    --length 200"
```

### Launch Streamlit comparison UI

```bash
sudo bash -l -c "/usr/local/share/pynq-venv/bin/streamlit run \
    ~/Desktop/transformer_demo/inference_ui.py \
    --server.port 8501 --server.address 0.0.0.0"
```

Open `http://192.168.50.108:8501` — the UI runs both FPGA and CPU inference,
displaying per-component latency in a 2×3 matplotlib grid with speedup badges.

> **Why `sudo bash -l`?**
> XRT (Xilinx RunTime) variables are set by `/etc/profile.d/xrt_setup.sh`,
> sourced only in login shells.  `sudo bash -l -c "..."` opens a root login
> shell that sources all `/etc/profile.d/*.sh` scripts before running the
> command.  Plain `sudo python ...` loses these variables and PYNQ cannot find
> the Zynq fabric.

### Verify BRAM loading

On first run you should see:
```
MatmulIP: charlm_matmul_wq  — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_wk  — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_wv  — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_wo  — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_w1lo — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_w1hi — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_w2lo — BRAM loaded (64 KB) ✓
MatmulIP: charlm_matmul_w2hi — BRAM loaded (64 KB) ✓
MatmulIP: all 8 BRAM instances loaded ✓
```

---

## File Reference

```
basic_charlm/
├── data/
│   ├── bpe_spm.model           BPE tokenizer (SentencePiece, 1024 vocab)
│   ├── bpe_spm.vocab           Human-readable vocabulary
│   └── test.txt                Sample text for perplexity evaluation
│
├── hls/
│   ├── charlm_attention.h      Header: dimensions, types, function prototype
│   ├── charlm_attention.cpp    Multi-head attention + KV cache HLS kernel
│   ├── charlm_matmul.h         Header: BRAM mode constants & function prototype
│   ├── charlm_matmul.cpp       BRAM matmul HLS kernel (LOAD + COMPUTE modes)
│   ├── build_matmul.tcl        Vitis HLS synthesis script
│   ├── run_tb.tcl              HLS C-simulation testbench runner
│   ├── generate_recip_lut_h.py Generates reciprocal LUT for softmax
│   └── test_vectors/
│       └── testbench_charlm.cpp  C++ verification testbench
│
├── hw_design/
│   ├── build_design.tcl        Vivado block design + bitstream build script
│   │                           (8 BRAM matmul + attention + SmartConnect)
│   ├── driver.py               PYNQ inference driver
│   │                           (AttentionIP + MatmulIP with 8-instance dict)
│   ├── inference_ui.py         Streamlit FPGA-vs-CPU comparison UI
│   └── ip_repo/
│       ├── attention_ip/       HLS-exported attention IP (copy here after synthesis)
│       └── matmul_ip/          HLS-exported matmul IP (copy here after synthesis)
│
├── pytorch/
│   ├── model.py                TransformerLM model definition
│   ├── train.py                Training script (D_MODEL=256, BPE 1024)
│   ├── quantize.py             INT8 symmetric per-tensor quantisation
│   ├── export_weights.py       Float32 weight export for software fallback
│   ├── infer.py                Pure-PyTorch inference reference
│   └── train_bpe_spm.py        SentencePiece BPE tokenizer training
│
└── weights/
    ├── embed_table_int8.npy    Embedding table (1024 × 256)
    ├── WQ/WK/WV/WO_int8.npy    Attention projections (256 × 256 each)
    ├── W1_int8.npy              FFN up-projection (512 × 256)
    ├── W2_int8.npy              FFN down-projection (256 × 512)
    ├── lm_head_int8.npy         Language model head (1024 × 256)
    └── *_scale.npy              Per-tensor quantisation scales
```

---

## Known Limitations & Future Work

### Current limitations

1. **`lm_head` in numpy** — The 1024-row LM head (256 KB) cannot fit in BRAM
   alongside the 8 inference tiles.  It runs on ARM NEON and accounts for
   roughly 20% of per-token latency.

2. **Sequential matmul calls** — WQ, WK, WV have no data dependencies and could
   start simultaneously.  The current driver calls them serially via AXI-Lite
   polling loops.  Starting all three before polling would unlock ~3× speedup on
   the QKV step.

3. **AXI-Lite polling overhead** — Each `while not (ip.read(...) & AP_DONE)`
   loop burns ~10–50 µs in Python interpreter + AXI-Lite round-trip latency.
   Interrupt-driven `pynq.DefaultIP` callbacks would reduce this overhead.

4. **INT8 saturation** — `MATMUL_SCALE=0.1` is a fixed global clamp.  For
   activations with high dynamic range, this can saturate output INT8 values.
   Per-token dynamic input scaling (quantise `x` to the full INT8 range before
   each call) partially mitigates this, and is already implemented in the driver.

5. **Single-token throughput only** — Batch size is always 1 (autoregressive).

### Future improvements

- **Parallel QKV**: issue AP_START for wq/wk/wv simultaneously; poll all three
  AP_DONE in one loop → ~3× faster QKV step.

- **lm_head in PL**: Use INT4 weights (halves tile to 32 KB) to fit 4 more
  instances within budget.  Requires INT4-aware training and new HLS kernel.

- **Streaming FFN**: Connect W1 output to W2 input via on-chip FIFO → eliminates
  the DDR round-trip for the intermediate `h` vector (512 bytes saved).

- **BRAM KV cache**: Move the 32 KB KV cache from DDR into PL BRAM, eliminating
  6 AXI HP0 transfers for the attention IP each token.

- **Larger model**: D_MODEL=512 would require 4× BRAM per tile.  Use a ZU9EG
  (2.5 MB BRAM) or apply INT4 quantisation to stay within XCK26 budget.

- **INT4 quantisation**: Halves per-tile BRAM to 32 KB, enabling lm_head tiles
  and a 2-layer model within the existing XCK26 BRAM budget.

