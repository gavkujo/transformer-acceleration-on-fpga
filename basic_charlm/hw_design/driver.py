"""
driver.py — KR260 BPE Transformer Inference Driver (BRAM matmul)
================================================================
Runs autoregressive text generation using:
  PL (FPGA)  : charlm_attention IP  (INT8 multi-head attention, KV cache)
               charlm_matmul ×4     (BRAM-resident weight tiles, WQ/WK/WV/WO; FFN in numpy)
  PS (ARM)   : embed lookup, lm_head projection, residuals, sampling

HLS IP dimensions (must match hls/charlm_attention.h and hls/charlm_matmul.h):
    D_MODEL=256, N_HEADS=8, D_HEAD=32, WINDOW_SIZE=64, INT8 QKV, ap_fixed<16,8> attn output

BRAM matmul architecture:
  - Each charlm_matmul instance stores its 256×256×1 B = 64 KB weight tile in on-chip BRAM.
  - At overlay load time, a one-shot LOAD DMA transfers the tile from DDR → BRAM.
  - Per-token: COMPUTE mode transfers only X (256 B) + Y (256 B) across AXI.
  - lm_head (1024×256, 4×64 KB) stays in numpy — exceeds remaining BRAM budget.

PS/PL split per token:
    1. embed_table[token_id]              → x [D_MODEL]        (PS)
    2–4. x → WQ/WK/WV projections         → Q/K/V [D_MODEL]   (PL matmul)
    5.  charlm_attention(Q,K,V,cache,len) → attn_out [D_MODEL] (PL attention)
    6.  attn_out + x @ WO.T               → x_res   [D_MODEL]  (PL matmul + PS add)
    7.  ReLU(x_res @ W1.T) @ W2.T         → ffn     [D_MODEL]  (PS numpy, float32)
    8.  ffn @ lm_head.T                   → logits  [VOCAB]    (PS numpy)
    9.  temperature + top-k sample        → next token_id      (PS)

AXI-Lite register map (charlm_attention IP, from synthesis):
    0x00  ap_ctrl     (ap_start[0], ap_done[1], ap_idle[2], ap_ready[3])
    0x10  Q_token     (64-bit physical address low 32)
    0x14  Q_token     (high 32)
    0x1c  K_token     (low 32)
    0x20  K_token     (high 32)
    0x28  V_token     (low 32)
    0x2c  V_token     (high 32)
    0x34  K_cache     (low 32)
    0x38  K_cache     (high 32)
    0x40  V_cache     (low 32)
    0x44  V_cache     (high 32)
    0x4c  cache_len   (32-bit int)
    0x54  Out         (low 32)
    0x58  Out         (high 32)

AXI-Lite register map (charlm_matmul IP, estimated — verify from csynth.rpt):
    0x00  ap_ctrl
    0x10/0x14  X address (COMPUTE mode input)
    0x1c/0x20  W_load address (LOAD mode weight source)
    0x28/0x2c  Y address (COMPUTE mode output)
    0x34  mode  (0=COMPUTE, 1=LOAD)

Usage (on KR260 with PYNQ overlay loaded):
    python driver.py --bitstream transformer_kr260.bit --prompt "The future of"
    python driver.py --software --prompt "The future of"   # numpy reference, no board
"""

import argparse
import os
import time
import numpy as np

# ── Model / IP configuration ──────────────────────────────────────────────────
D_MODEL     = 256    # matches hls/charlm_attention.h
N_HEADS     = 8
D_HEAD      = D_MODEL // N_HEADS   # 32
FFN_DIM     = 512
VOCAB_SIZE  = None   # set after loading BPE model
WINDOW_SIZE = 64     # matches WINDOW_SIZE in charlm_attention.h
MAX_SEQ     = WINDOW_SIZE
CACHE_SIZE  = WINDOW_SIZE * D_MODEL   # 64*256 = 16384 int8 elements

# charlm_attention output is ap_fixed<16,8> → 16 bits per element.
# To convert stored int16 → float32: divide by 2^8 = 256.
ATTN_OUT_SCALE = 1.0 / 256.0

# QKV quantisation: clip projected values to ±QKV_CLIP before INT8 quantisation.
# With D_HEAD=32 and clip=4: max |score| = 32*4*4/6 ≈ 85 < 128 (ap_fixed<16,8> safe).
QKV_CLIP = 4.0

# AXI-Lite register offsets (attention IP)
CTRL_REG      = 0x00
Q_ADDR_L      = 0x10;  Q_ADDR_H      = 0x14
K_ADDR_L      = 0x1c;  K_ADDR_H      = 0x20
V_ADDR_L      = 0x28;  V_ADDR_H      = 0x2c
KCACHE_ADDR_L = 0x34;  KCACHE_ADDR_H = 0x38
VCACHE_ADDR_L = 0x40;  VCACHE_ADDR_H = 0x44
CACHE_LEN_REG = 0x4c
OUT_ADDR_L    = 0x54;  OUT_ADDR_H    = 0x58
AP_START = 0x1
AP_DONE  = 0x2

# AXI-Lite register offsets (charlm_matmul IP — BRAM+mode version, from csynth.rpt)
# Function signature: charlm_matmul(X, W_load, Y, mode)
# X and W_load share bundle=gmem0 (same physical m_axi port) but get separate
# AXI-Lite address registers.  mode is a 32-bit scalar.
# ⚠ Confirm these after re-synthesis: check csynth.rpt "AXI-Lite Adapter" section.
MM_CTRL_REG = 0x00
MM_X_ADDR_L = 0x10;  MM_X_ADDR_H = 0x14   # X input (COMPUTE mode)
MM_W_ADDR_L = 0x1c;  MM_W_ADDR_H = 0x20   # W_load (LOAD mode)
MM_Y_ADDR_L = 0x28;  MM_Y_ADDR_H = 0x2c   # Y output (COMPUTE mode)
MM_MODE_REG = 0x34                          # 0 = COMPUTE, 1 = LOAD
MM_MODE_COMPUTE = 0
MM_MODE_LOAD    = 1

# Ordered list of weight-tile names — MUST match address map in build_design.tcl
# (charlm_matmul_wq @ 0xA0001000 .. charlm_matmul_w2hi @ 0xA0008000)
MM_IP_NAMES = ['charlm_matmul_wq', 'charlm_matmul_wk',
               'charlm_matmul_wv', 'charlm_matmul_wo']

# Auto-detect layout:
#   Board layout: weights/ and bpe_spm.model sit next to driver.py
#   Dev layout:   weights/ is ../weights/, model is ../data/bpe_spm.model
_HERE2 = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_HERE2, 'weights')):
    WEIGHTS_DIR = os.path.join(_HERE2, 'weights')
    BPE_MODEL   = os.path.join(_HERE2, 'bpe_spm.model')
else:
    WEIGHTS_DIR = os.path.join(_HERE2, '..', 'weights')
    BPE_MODEL   = os.path.join(_HERE2, '..', 'data', 'bpe_spm.model')


# ── Weight loading ─────────────────────────────────────────────────────────────
def load_weights():
    """Loads all float32 weights (dequantised from INT8 save)."""
    def lf(name):
        """Load float32: if _int8 + _scale pair exists, dequantise. Else load .npy."""
        p_int8  = f'{WEIGHTS_DIR}/{name}_int8.npy'
        p_scale = f'{WEIGHTS_DIR}/{name}_scale.npy'
        if os.path.exists(p_int8) and os.path.exists(p_scale):
            scale = float(np.load(p_scale).flat[0])
            return np.load(p_int8).astype(np.float32) * scale
        return np.load(f'{WEIGHTS_DIR}/{name}.npy').astype(np.float32)

    w = {}
    for name in ['embed_table', 'WQ', 'WK', 'WV', 'WO', 'W1', 'W2', 'lm_head']:
        w[name] = lf(name)
        print(f"  {name:15s} shape={w[name].shape}")
    return w


def load_raw_weights():
    """Load INT8 weight arrays + per-tensor scales for the 4 matmul IPs (WQ/WK/WV/WO)."""
    raw = {}
    for name in ['WQ', 'WK', 'WV', 'WO']:
        p_int8  = f'{WEIGHTS_DIR}/{name}_int8.npy'
        p_scale = f'{WEIGHTS_DIR}/{name}_scale.npy'
        if not (os.path.exists(p_int8) and os.path.exists(p_scale)):
            raise FileNotFoundError(f'INT8 weights missing for {name}: {p_int8}')
        raw[name] = (np.load(p_int8), float(np.load(p_scale).flat[0]))
    return raw


# ── Quantise helpers ───────────────────────────────────────────────────────────
def proj_and_quantise(x_f32, W_f32):
    """Project x (1D [D]) through W ([D_out, D]) and output INT8 clamped to QKV_CLIP."""
    proj = x_f32 @ W_f32.T      # [D_out]
    proj_clipped = np.clip(proj, -QKV_CLIP, QKV_CLIP)
    scale = QKV_CLIP / 127.0
    q_int8 = np.clip(np.round(proj_clipped / scale), -128, 127).astype(np.int8)
    return q_int8


def _clip_quantise(x_f32, clip_val):
    """Clip float32 vector to ±clip_val and quantise to INT8."""
    clipped = np.clip(x_f32, -clip_val, clip_val)
    scale = clip_val / 127.0
    return np.clip(np.round(clipped / scale), -128, 127).astype(np.int8)


# ── Software-reference attention (mirrors charlm_attention.cpp) ───────────────
_EXP_LUT = [1.0, 0.367879, 0.135335, 0.049787, 0.018316,
            0.006738, 0.002479, 0.000912, 0.000335, 0.000123, 0.000045]
_RECIP_LUT_STEP  = 0.25
_RECIP_LUT_START = 0.25   # minimum sum covered by the LUT
_RECIP_LUT = None          # built lazily in _sw_attention

def _build_recip_lut():
    global _RECIP_LUT
    if _RECIP_LUT is None:
        _RECIP_LUT = np.array([1.0 / ((i + 1) * _RECIP_LUT_STEP)
                                for i in range(256)], dtype=np.float32)

def _exp_rr(x):
    if x < -10: return 0.0
    if x >= 0:  return 1.0
    ax = -x
    n  = min(int(ax), 10)
    f  = ax - n
    ef = 1 - f + f*f/2 - f*f*f/6
    return _EXP_LUT[n] * max(0.0, ef)

def _softmax_window(scores, win_len):
    s = scores[:win_len]
    mx = s.max()
    ev = np.array([_exp_rr(float(v) - float(mx)) for v in s], dtype=np.float32)
    sm = ev.sum()
    if sm < 1e-9: sm = 1e-9
    return ev / sm

def sw_attention(q_int8, k_cache_np, v_cache_np, cache_len):
    """Software reference: mirrors charlm_attention.cpp exactly."""
    _build_recip_lut()
    SCALE = 6   # SCALE_FACTOR matches charlm_attention.h
    Q = q_int8.astype(np.float32)
    new_len   = cache_len + 1
    win_start = max(0, new_len - WINDOW_SIZE)
    win_len   = new_len - win_start

    out = np.zeros(D_MODEL, dtype=np.float32)
    for h in range(N_HEADS):
        hd = h * D_HEAD
        Q_h = Q[hd:hd+D_HEAD]
        scores = np.zeros(WINDOW_SIZE, dtype=np.float32)
        for w in range(win_len):
            j = (win_start + w) % WINDOW_SIZE
            scores[w] = np.dot(Q_h, k_cache_np[j, hd:hd+D_HEAD].astype(np.float32)) / SCALE
        attn = _softmax_window(scores, win_len)
        for d in range(D_HEAD):
            val = 0.0
            for w in range(win_len):
                j = (win_start + w) % WINDOW_SIZE
                val += float(attn[w]) * float(v_cache_np[j, hd+d])
            out[hd+d] = val
    return out


# ── PYNQ driver class ─────────────────────────────────────────────────────────
class AttentionIP:
    """Thin wrapper around the charlm_attention AXI-Lite register map."""

    def __init__(self, ip, allocate):
        self._ip = ip
        self._alloc = allocate
        # Allocate DMA-contiguous buffers
        self.q_buf   = allocate(shape=(D_MODEL,),      dtype=np.int8)
        self.k_buf   = allocate(shape=(D_MODEL,),      dtype=np.int8)
        self.v_buf   = allocate(shape=(D_MODEL,),      dtype=np.int8)
        self.kc_buf  = allocate(shape=(CACHE_SIZE,),   dtype=np.int8)
        self.vc_buf  = allocate(shape=(CACHE_SIZE,),   dtype=np.int8)
        # ap_fixed<16,8> output → 16 bits per element
        self.out_buf = allocate(shape=(D_MODEL,),      dtype=np.int16)
        self.kc_buf[:] = 0
        self.vc_buf[:] = 0

    def _set_addr(self, reg_lo, reg_hi, buf):
        pa = buf.physical_address
        self._ip.write(reg_lo, int(pa & 0xFFFFFFFF))
        self._ip.write(reg_hi, int((pa >> 32) & 0xFFFFFFFF))

    def run(self, q_int8, k_int8, v_int8, cache_len):
        self.q_buf[:] = q_int8
        self.k_buf[:] = k_int8
        self.v_buf[:] = v_int8
        self.q_buf.flush(); self.k_buf.flush(); self.v_buf.flush()

        self._set_addr(Q_ADDR_L,      Q_ADDR_H,      self.q_buf)
        self._set_addr(K_ADDR_L,      K_ADDR_H,      self.k_buf)
        self._set_addr(V_ADDR_L,      V_ADDR_H,      self.v_buf)
        self._set_addr(KCACHE_ADDR_L, KCACHE_ADDR_H, self.kc_buf)
        self._set_addr(VCACHE_ADDR_L, VCACHE_ADDR_H, self.vc_buf)
        self._set_addr(OUT_ADDR_L,    OUT_ADDR_H,    self.out_buf)
        self._ip.write(CACHE_LEN_REG, int(cache_len))

        t0 = time.perf_counter()
        self._ip.write(CTRL_REG, AP_START)
        while not (self._ip.read(CTRL_REG) & AP_DONE):
            pass
        t1 = time.perf_counter()

        self.out_buf.invalidate()
        self.kc_buf.invalidate()
        self.vc_buf.invalidate()

        # ap_fixed<16,8>: stored int16 / 2^8 = float
        out_f32 = np.array(self.out_buf, dtype=np.float32) * ATTN_OUT_SCALE
        return out_f32, (t1 - t0) * 1e6

    def reset_cache(self):
        self.kc_buf[:] = 0
        self.vc_buf[:] = 0
        self.kc_buf.flush()
        self.vc_buf.flush()


# ── Matmul IP driver ───────────────────────────────────────────────────────────
class MatmulIP:
    """
    PYNQ driver for 4 per-instance charlm_matmul BRAM IPs (WQ/WK/WV/WO).

    Architecture:
      Each IP instance permanently owns one 256×256 INT8 weight tile in
      on-chip BRAM (64 KB).  At __init__, each is sent its tile via a
      one-shot LOAD operation (DDR → BRAM, ~64 KB transferred once per IP).
      Per-token: COMPUTE mode transfers only X (256 B) + Y (256 B) across AXI.
      W1/W2/lm_head run in float32 numpy on ARM for best quality and to stay
      within the XCK26 BRAM budget.

    Instance → weight mapping:
      charlm_matmul_wq   WQ   [256×256]  Q projection
      charlm_matmul_wk   WK   [256×256]  K projection
      charlm_matmul_wv   WV   [256×256]  V projection
      charlm_matmul_wo   WO   [256×256]  output projection

    Dequant formula:  Y_float = Y_int8 * sx * sw * 10.0
    """

    # Mapping from logical op key → (ip_name, weight_name, row_slice, col_slice)
    # row_slice/col_slice only for W1/W2 tiling.
    _TILE_MAP = {
        'wq': ('charlm_matmul_wq', 'WQ', None, None),
        'wk': ('charlm_matmul_wk', 'WK', None, None),
        'wv': ('charlm_matmul_wv', 'WV', None, None),
        'wo': ('charlm_matmul_wo', 'WO', None, None),
    }

    def __init__(self, ips: dict, allocate, raw_weights):
        """
        Parameters
        ----------
        ips : dict  {'charlm_matmul_wq': overlay.charlm_matmul_wq, ...}
        allocate : pynq.allocate
        raw_weights : dict from load_raw_weights() — keyed by weight name
        """
        self._ips   = ips
        self._alloc = allocate

        # Per-instance buffers (one X/Y/W_load set each, DMA-contiguous)
        self._x_bufs = {}
        self._y_bufs = {}
        self._w_bufs = {}
        self._w_scale = {}

        for key, (ip_name, wname, rslc, cslc) in self._TILE_MAP.items():
            w_int8, w_scale = raw_weights[wname]

            # Extract the correct 256×256 sub-tile
            if cslc is not None:
                tile = np.ascontiguousarray(w_int8[:, cslc[0]:cslc[1]])   # W2 col split
            elif rslc is not None:
                tile = np.ascontiguousarray(w_int8[rslc[0]:rslc[1], :])   # W1 row split
            else:
                tile = np.ascontiguousarray(w_int8)

            self._x_bufs[key] = allocate(shape=(D_MODEL,),         dtype=np.int8)
            self._y_bufs[key] = allocate(shape=(D_MODEL,),         dtype=np.int8)
            self._w_bufs[key] = allocate(shape=(D_MODEL * D_MODEL,), dtype=np.int8)
            self._w_bufs[key][:] = tile.flatten()
            self._w_bufs[key].flush()
            self._w_scale[key] = w_scale

            # Send to BRAM once — this is the only time 64 KB crosses AXI
            self._load_bram(ips[ip_name], self._w_bufs[key])
            print(f"  MatmulIP: {ip_name} — BRAM loaded ({tile.nbytes//1024} KB) ✓")

        print(f"MatmulIP: all 4 BRAM instances loaded ✓")

    # ------------------------------------------------------------------
    def _set_addr(self, ip, reg_lo, reg_hi, buf):
        pa = buf.physical_address
        ip.write(reg_lo, int(pa & 0xFFFFFFFF))
        ip.write(reg_hi, int((pa >> 32) & 0xFFFFFFFF))

    def _load_bram(self, ip, w_buf):
        """One-shot LOAD: transfer w_buf (64 KB) from DDR → IP BRAM."""
        self._set_addr(ip, MM_W_ADDR_L, MM_W_ADDR_H, w_buf)
        ip.write(MM_MODE_REG, MM_MODE_LOAD)
        ip.write(MM_CTRL_REG, AP_START)
        while not (ip.read(MM_CTRL_REG) & AP_DONE):
            pass

    def _run_tile(self, ip_name, key, x_int8):
        """
        COMPUTE mode for one 256×256 tile.
        Writes X (256 B), triggers IP, reads back Y (256 B).
        Returns np.int8 array [D_MODEL].
        """
        ip  = self._ips[ip_name]
        xb  = self._x_bufs[key]
        yb  = self._y_bufs[key]

        xb[:] = x_int8
        xb.flush()

        self._set_addr(ip, MM_X_ADDR_L, MM_X_ADDR_H, xb)
        self._set_addr(ip, MM_Y_ADDR_L, MM_Y_ADDR_H, yb)
        ip.write(MM_MODE_REG, MM_MODE_COMPUTE)
        ip.write(MM_CTRL_REG, AP_START)
        while not (ip.read(MM_CTRL_REG) & AP_DONE):
            pass

        yb.invalidate()
        return np.array(yb, dtype=np.int8)

    # ------------------------------------------------------------------
    def run(self, x_f32, op):
        """
        Compute x_f32 @ W.T for the given op key.
        Returns (result_float32, latency_us).
        op: 'WQ' | 'WK' | 'WV' | 'WO'
        Note: W1/W2/lm_head run in float32 numpy on ARM.
        """
        t0 = time.perf_counter()

        abs_max = float(np.max(np.abs(x_f32)))
        sx = max(abs_max, 1e-6) / 127.0
        x_i8 = np.clip(np.round(x_f32 / sx), -128, 127).astype(np.int8)

        key     = op.lower()
        ip_name = self._TILE_MAP[key][0]
        y       = self._run_tile(ip_name, key, x_i8).astype(np.float32)
        result  = y * (sx * self._w_scale[key] * 10.0)

        return result, (time.perf_counter() - t0) * 1e6


# ── Full inference model ───────────────────────────────────────────────────────
class TransformerLM:
    """
    One-layer BPE transformer.

    Modes:
      pynq      — requires PYNQ overlay with charlm_attention_0 IP
      software  — pure numpy (no board needed, uses charlm_attention.cpp reference)
    """

    def __init__(self, bitstream=None, ip_name='charlm_attention_0'):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=BPE_MODEL)
        global VOCAB_SIZE
        VOCAB_SIZE = self.sp.get_piece_size()
        print(f"BPE vocab size: {VOCAB_SIZE}")

        print("Loading weights...")
        self.w = load_weights()
        self.mode = 'software'

        if bitstream is not None:
            self._init_pynq(bitstream, ip_name)

        # Software-mode caches (numpy arrays for sw_attention)
        self._k_cache_np = np.zeros((WINDOW_SIZE, D_MODEL), dtype=np.int8)
        self._v_cache_np = np.zeros((WINDOW_SIZE, D_MODEL), dtype=np.int8)
        self.cache_len   = 0

        self._lat_attn   = []
        self._lat_ps     = []

    def _init_pynq(self, bitstream, ip_name):
        try:
            from pynq import Overlay, allocate
            print(f"Loading overlay: {bitstream}")
            self._overlay = Overlay(bitstream)
            self._attn_ip = AttentionIP(
                getattr(self._overlay, ip_name), allocate)
            print(f"Attention IP ({ip_name}) loaded ✓")

            # Collect all 8 matmul IP instances from the overlay
            raw = load_raw_weights()
            ips = {}
            for ipn in MM_IP_NAMES:
                ips[ipn] = getattr(self._overlay, ipn)
            self._mm_ip = MatmulIP(ips, allocate, raw)
            self.mode = 'pynq'
        except ImportError:
            print("PYNQ not available — software mode")
        except Exception as e:
            print(f"PYNQ init failed ({e}) — software mode")

    def reset(self):
        self.cache_len = 0
        self._k_cache_np[:] = 0
        self._v_cache_np[:] = 0
        if self.mode == 'pynq':
            self._attn_ip.reset_cache()

    def _step(self, token_id):
        """Run one transformer step. Returns logits [VOCAB_SIZE]."""
        w = self.w

        # 1. Embedding lookup (always CPU — just a table index)
        x = w['embed_table'][token_id]   # [D_MODEL] float32

        if self.mode == 'pynq':
            mm = self._mm_ip

            # 2. QKV projections via PL matmul → re-quantise for attention IP (±4 clip)
            Q_f32, _ = mm.run(x, 'WQ')
            K_f32, _ = mm.run(x, 'WK')
            V_f32, _ = mm.run(x, 'WV')
            Q_int8 = _clip_quantise(Q_f32, QKV_CLIP)
            K_int8 = _clip_quantise(K_f32, QKV_CLIP)
            V_int8 = _clip_quantise(V_f32, QKV_CLIP)

            # 3. Multi-head attention (PL)
            attn_out, lat_attn = self._attn_ip.run(Q_int8, K_int8, V_int8, self.cache_len)
            self.cache_len = min(self.cache_len + 1, WINDOW_SIZE)
            self._lat_attn.append(lat_attn)

            # 4. Output projection + residual (PL)
            wo_out, _ = mm.run(attn_out, 'WO')
            proj_out = x + wo_out

            # 5. FFN: float32 on ARM (W1/W2 never cross AXI — best quality)
            h_ffn_raw = proj_out @ self.w['W1'].T
            h_ffn     = np.maximum(0.0, h_ffn_raw)
            ffn_out   = proj_out + h_ffn @ self.w['W2'].T

            # 6. LM head — stays in numpy (too large for BRAM: 4×64 KB > budget)
            logits = ffn_out @ self.w['lm_head'].T

        else:
            # Software mode — pure numpy
            Q_int8 = proj_and_quantise(x, w['WQ'])
            K_int8 = proj_and_quantise(x, w['WK'])
            V_int8 = proj_and_quantise(x, w['WV'])

            write_pos = self.cache_len % WINDOW_SIZE
            self._k_cache_np[write_pos] = K_int8
            self._v_cache_np[write_pos] = V_int8
            t_sw0 = time.perf_counter()
            attn_out = sw_attention(Q_int8, self._k_cache_np, self._v_cache_np, self.cache_len)
            lat_attn = (time.perf_counter() - t_sw0) * 1e6
            self.cache_len = min(self.cache_len + 1, WINDOW_SIZE)
            self._lat_attn.append(lat_attn)

            proj_out = x + attn_out @ w['WO'].T
            h_ffn    = np.maximum(0.0, proj_out @ w['W1'].T)
            ffn_out  = proj_out + h_ffn @ w['W2'].T
            logits   = ffn_out @ w['lm_head'].T

        return logits

    def generate(self, prompt, max_new_tokens=200, temperature=0.8, top_k=40):
        """Autoregressive generation."""
        self.reset()
        prompt_ids = self.sp.encode(prompt.upper())

        # Feed context tokens (no output)
        for tid in prompt_ids[:-1]:
            self._step(tid)

        # Autoregressive loop
        token_ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            logits   = self._step(token_ids[-1])
            next_id  = _sample(logits, temperature, top_k, unk_id=0)
            token_ids.append(next_id)

        return self.sp.decode(token_ids)

    def latency_summary(self):
        def avg(l): return sum(l)/len(l) if l else 0.0
        a = avg(self._lat_attn)
        p = avg(self._lat_ps)
        print(f"  Attention (PL)  : {a:.1f} µs/token")
        print(f"  PS compute      : {p:.1f} µs/token")
        print(f"  Total           : {a+p:.1f} µs/token")
        print(f"  Mode            : {self.mode}")


def _sample(logits, temperature, top_k, unk_id=0):
    """Temperature + top-k sampling, suppressing <unk>."""
    logits = logits.astype(np.float32)
    logits[unk_id] = -1e9
    logits /= max(temperature, 1e-6)
    logits -= logits.max()
    probs = np.exp(logits)
    if top_k and top_k < len(probs):
        topk_idx = np.argpartition(probs, -top_k)[-top_k:]
        mask = np.zeros(len(probs), dtype=bool)
        mask[topk_idx] = True
        probs[~mask] = 0.0
    s = probs.sum()
    if s < 1e-9:
        return int(np.argmax(logits))
    probs /= s
    return int(np.random.choice(len(probs), p=probs))


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KR260 BPE Transformer')
    parser.add_argument('--bitstream',  default=None,
                        help='Path to .bit overlay (omit for software mode)')
    parser.add_argument('--prompt',     default='The future of artificial intelligence',
                        help='Generation prompt')
    parser.add_argument('--length',     type=int, default=200,
                        help='Number of new tokens to generate')
    parser.add_argument('--temperature',type=float, default=0.8)
    parser.add_argument('--top_k',      type=int, default=40)
    parser.add_argument('--software',   action='store_true',
                        help='Force software mode (ignore --bitstream)')
    args = parser.parse_args()

    bitstream = None if args.software else args.bitstream
    lm = TransformerLM(bitstream=bitstream)

    print(f"\nPrompt: {repr(args.prompt)}")
    print(f"Generating {args.length} tokens ({lm.mode} mode)...\n")
    t0 = time.perf_counter()
    out = lm.generate(args.prompt, args.length, args.temperature, args.top_k)
    elapsed = time.perf_counter() - t0

    print("─" * 60)
    print(out)
    print("─" * 60)
    print(f"\nGenerated {args.length} tokens in {elapsed:.2f}s "
          f"({args.length/elapsed:.1f} tok/s)")
    lm.latency_summary()


# TODO: Implement full token-by-token loop, embedding lookup, QKV projection, FFN, LM head