# Transformer Acceleration on FPGA

Transformer inference accelerated on the **AMD Kria KR260** (`xck26-sfvc784-2LV-c`).
Compute kernels are written in **Vitis HLS 2024.2**, integrated with **Vivado**, and driven
from the board's ARM cores with **PYNQ**.

The repo has two parts:

| Folder | What it is |
|---|---|
| [`transformer_experiment/`](transformer_experiment/README.md) | A milestone-by-milestone build-up of transformer kernels in HLS, from a matrix multiply to INT4 sparse KV-cache attention deployed on the board |
| [`basic_charlm/`](basic_charlm/README.md) | An end-to-end BPE language model: trained in PyTorch, quantized to INT8, with every matmul and attention running on the FPGA, plus a live Streamlit demo |

---

## basic_charlm: BPE language model on the KR260

A single-layer decoder-only transformer that generates text token by token on the board.

| Hyperparameter | Value |
|---|---|
| Model dimension | 256 |
| Heads | 8 (32 dimensions each) |
| FFN dimension | 512 |
| Attention window / KV cache | 64 tokens |
| Vocabulary | 1024 (SentencePiece BPE) |
| Weights | INT8, symmetric per-tensor |

### Hardware

```
ARM Cortex-A53 (PS)                        Programmable Logic (PL)
─────────────────────                      ───────────────────────────────────────
BPE tokenizer                              charlm_attention
embedding lookup        ── AXI-Lite ──►      8-head attention + circular KV cache
residual adds                                LUT-based exp / reciprocal softmax
lm_head + top-k sampling ◄── AXI HP0 ──    charlm_matmul × 8
                                             wq · wk · wv · wo · w1lo · w1hi · w2lo · w2hi
                                             INT8 GEMV, 256×256 weights resident in BRAM
```

- **`charlm_matmul`** has two modes. In LOAD mode it copies its 64 KB weight tile from DDR into
  BRAM once at startup. In COMPUTE mode it moves only the 256-byte input and output vectors for each
  token. The weight array is split 8 ways so it does 8 MACs per cycle.
- **`charlm_attention`** processes one token per call. It writes K/V into a 64-entry circular cache,
  then computes scaled dot-product attention for all 8 heads, with `ap_fixed<16,8>` output.
- The Vivado block design connects all 9 IPs: an AXI interconnect for control and a SmartConnect
  that routes their data ports into the PS HP0 port, all clocked at 100 MHz.

### Contents

```
basic_charlm/
├── pytorch/       model.py, train.py, quantize.py, export_weights.py, infer.py, train_bpe_spm.py
├── data/          SentencePiece BPE model + vocab
├── hls/           charlm_matmul / charlm_attention kernels, testbench, build scripts
└── hw_design/     Vivado block design TCL, packaged IP, PYNQ driver, Streamlit UI
```

### Flow

```bash
# 1. Train and quantize
cd basic_charlm/pytorch
python train.py
python quantize.py

# 2. Synthesize HLS IP
cd ../hls
vitis_hls -f build_matmul.tcl

# 3. Build the bitstream
cd ../hw_design
vivado -mode batch -source build_design.tcl
```

On the KR260:

```bash
# CLI generation
sudo bash -l -c "/usr/local/share/pynq-venv/bin/python driver.py --bitstream transformer_kr260.bit --prompt 'The future of artificial intelligence' --length 200"
```

```bash
# Streamlit UI: FPGA vs CPU side by side, with per-component latency
sudo bash -l -c "/usr/local/share/pynq-venv/bin/streamlit run inference_ui.py --server.port 8501 --server.address 0.0.0.0"
```

---

## transformer_experiment: milestones

Each milestone has HLS source, a C-simulation testbench checked against PyTorch-generated golden
vectors, and a build script.

| Milestone | Description | Latency | BRAM | DSP | Max error |
|---|---|---|---|---|---|
| M1 | Environment setup (adder) | — | — | — | — |
| M2 | INT8 matmul, 16×16 to 32×32 pipelined | 4,116 → 3,136 cycles | 0 | 8–512 | exact |
| M3 | Tiled matmul, 64×64 and 128×128 | 16,881 / 86,057 cycles | 6 | 550 | exact |
| M4 | Single- and 4-head attention | 83,883 cycles (4-head) | 16 | 21 | 0.26% |
| M5 | AXI4-Stream + DATAFLOW | 83,809 cycle interval | 14 | 23 | 0.39% |
| M6 | Autoregressive KV cache | 4,736 cycles/token | 15 | 23 | 0.05% |
| M7 | INT4 + sliding-window sparse attention (W=8) | 676–1,444 cycles/token | 14 | 13 | <0.23 abs |
| M8 | KR260 deployment + character-LM demo | ~10.5 µs/token on PL | 14 | 13 | — |

Notable techniques along the way:
- **Range-reduction exp** for softmax: an integer LUT plus a third-order Taylor series on the fractional part.
- **Reciprocal LUT** for softmax normalization, with no hardware divider.
- **Widened fixed-point accumulators** (`ap_fixed<32,18>`) to hold INT8 dot products.
- **Streaming + DATAFLOW** to overlap read, compute and write (−59% FF, −49% LUT vs `m_axi`).
- **On-chip KV cache** for token-by-token generation, 17.7× faster per step than recomputing the full context.
- **INT4 weights + block-sparse attention**: −43% DSP and roughly 3× faster per token.

```bash
(cd transformer_experiment/milestone4_attention    && bash scripts/build_multihead.sh -csim)
(cd transformer_experiment/milestone6_kvcache      && bash scripts/build_kvcache.sh -csim)
(cd transformer_experiment/milestone7_optimization && bash scripts/build_int4.sh -csim)
python transformer_experiment/milestone8_deployment/host/character_lm_demo.py   # software mode, no board
```

Each milestone folder has its own README or results log with full numbers.

---

## Requirements

- Vitis HLS 2024.2 and Vivado 2024.2
- Python 3.10+, PyTorch, SentencePiece, NumPy, Streamlit
- AMD Kria KR260 running PYNQ (Ubuntu 22.04) for on-board runs
