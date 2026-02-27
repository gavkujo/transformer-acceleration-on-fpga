"""
inference_ui.py — Streamlit inference comparison UI
=====================================================
Runs on the KR260 (or desktop in software mode).

    streamlit run inference_ui.py

Access from your desktop browser:  http://<kr260-ip>:8501

Two modes are benchmarked side-by-side for every prompt:
  • FPGA mode  — attention runs on PL fabric, rest on PS (ARM numpy)
  • CPU mode   — all computation on PS/desktop ARM (numpy only, no PL)

Usage on KR260:
    streamlit run inference_ui.py -- --bitstream transformer_kr260.bit

Usage on desktop (software reference only):
    streamlit run inference_ui.py
"""

import argparse
import sys
import time
import os
import numpy as np
import streamlit as st

# ── Parse --bitstream arg passed after `--` separator ────────────────────────
def _parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--bitstream', default=None)
    # Streamlit swallows sys.argv; look past the '--' separator
    try:
        idx = sys.argv.index('--')
        args, _ = parser.parse_known_args(sys.argv[idx+1:])
    except ValueError:
        args, _ = parser.parse_known_args([])
    return args

_args = _parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE        = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_HERE, 'weights')):
    WEIGHTS_DIR = os.path.join(_HERE, 'weights')
    BPE_MODEL   = os.path.join(_HERE, 'bpe_spm.model')
else:
    WEIGHTS_DIR = os.path.join(_HERE, '..', 'weights')
    BPE_MODEL   = os.path.join(_HERE, '..', 'data', 'bpe_spm.model')

# Bitstream: explicit --bitstream arg, or auto-detect next to this script
if _args.bitstream is not None:
    BITSTREAM = _args.bitstream
else:
    _auto = os.path.join(_HERE, 'transformer_kr260.bit')
    BITSTREAM = _auto if os.path.isfile(_auto) else None

# ── Import driver (same directory) ────────────────────────────────────────────
sys.path.insert(0, _HERE)

# We pull the inference primitives directly rather than re-importing the
# argparse-heavy __main__ block.
from driver import (
    load_weights, load_raw_weights, proj_and_quantise, sw_attention,
    _sample, _clip_quantise, MatmulIP, AttentionIP,
    D_MODEL, N_HEADS, D_HEAD, FFN_DIM, WINDOW_SIZE,
    ATTN_OUT_SCALE, CACHE_SIZE, QKV_CLIP, MM_IP_NAMES,
)

# ── BPE tokeniser (cached once) ───────────────────────────────────────────────
@st.cache_resource
def get_sp():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=BPE_MODEL)
    return sp

@st.cache_resource
def get_weights():
    return load_weights()

# ── PYNQ overlay (cached once, only on KR260) ─────────────────────────────────
@st.cache_resource
def get_pynq_ips():
    """Returns {'attn': AttentionIP, 'mm': MatmulIP} or None."""
    if BITSTREAM is None:
        return None
    try:
        import asyncio
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())
        from pynq import Overlay, allocate
        overlay = Overlay(BITSTREAM)
        attn_ip = AttentionIP(getattr(overlay, 'charlm_attention_0'), allocate)
        raw     = load_raw_weights()
        ips     = {name: getattr(overlay, name) for name in MM_IP_NAMES}
        mm_ip   = MatmulIP(ips, allocate, raw)
        return {'attn': attn_ip, 'mm': mm_ip}
    except Exception as e:
        st.warning(f"PYNQ init failed ({e}) — running in software mode.")
        return None

# ── Per-mode inference engine ─────────────────────────────────────────────────

class InferenceEngine:
    """
    Stateless inference for a single prompt in one mode.
    Returns generated text + per-step latency breakdown dict.
    """

    def __init__(self, mode: str, weights, sp, pynq_ips=None):
        self.mode     = mode          # 'fpga' or 'cpu'
        self.w        = weights
        self.sp       = sp
        self.attn_ip  = pynq_ips['attn'] if pynq_ips else None
        self.mm_ip    = pynq_ips['mm']   if pynq_ips else None

        # Software-mode KV caches
        self._k_cache  = np.zeros((WINDOW_SIZE, D_MODEL), dtype=np.int8)
        self._v_cache  = np.zeros((WINDOW_SIZE, D_MODEL), dtype=np.int8)
        self.cache_len = 0

    def _reset(self):
        self._k_cache[:] = 0
        self._v_cache[:] = 0
        self.cache_len   = 0
        if self.mode == 'fpga' and self.attn_ip is not None:
            self.attn_ip.reset_cache()

    def _step(self, token_id):
        w    = self.w
        lats = {}
        use_pl = (self.mode == 'fpga' and self.attn_ip is not None
                  and self.mm_ip is not None)

        # 1. Embed
        t = time.perf_counter()
        x = w['embed_table'][token_id]
        lats['embed_us'] = (time.perf_counter() - t) * 1e6

        # 2. QKV projections
        t = time.perf_counter()
        if use_pl:
            Q_f32, _ = self.mm_ip.run(x, 'WQ')
            K_f32, _ = self.mm_ip.run(x, 'WK')
            V_f32, _ = self.mm_ip.run(x, 'WV')
            Q = _clip_quantise(Q_f32, QKV_CLIP)
            K = _clip_quantise(K_f32, QKV_CLIP)
            V = _clip_quantise(V_f32, QKV_CLIP)
        else:
            Q = proj_and_quantise(x, w['WQ'])
            K = proj_and_quantise(x, w['WK'])
            V = proj_and_quantise(x, w['WV'])
        lats['proj_us'] = (time.perf_counter() - t) * 1e6

        # 3. Attention
        if use_pl:
            attn_out, lat_attn = self.attn_ip.run(Q, K, V, self.cache_len)
        else:
            wp = self.cache_len % WINDOW_SIZE
            self._k_cache[wp] = K
            self._v_cache[wp] = V
            t = time.perf_counter()
            attn_out  = sw_attention(Q, self._k_cache, self._v_cache, self.cache_len)
            lat_attn  = (time.perf_counter() - t) * 1e6
        lats['attn_us']  = lat_attn
        self.cache_len   = min(self.cache_len + 1, WINDOW_SIZE)

        # 4. WO (PL when available) + FFN W1/W2 always numpy (float32, best quality)
        t = time.perf_counter()
        if use_pl:
            wo_out, _ = self.mm_ip.run(attn_out, 'WO')
            proj_out  = x + wo_out
        else:
            proj_out  = x + attn_out @ w['WO'].T
        h_ffn   = np.maximum(0.0, proj_out @ w['W1'].T)
        ffn_out = proj_out + h_ffn @ w['W2'].T
        lats['ffn_us'] = (time.perf_counter() - t) * 1e6

        # 5. LM head — always numpy
        t = time.perf_counter()
        logits = ffn_out @ w['lm_head'].T
        lats['lm_head_us'] = (time.perf_counter() - t) * 1e6

        return logits, lats

    def generate(self, prompt: str, max_new_tokens: int,
                 temperature: float, top_k: int):
        self._reset()
        sp = self.sp
        prompt_ids = sp.encode(prompt.upper())

        all_lats = []

        # Feed context (no output)
        for tid in prompt_ids[:-1]:
            self._step(tid)

        token_ids = list(prompt_ids)
        t_wall0 = time.perf_counter()

        for _ in range(max_new_tokens):
            logits, lats = self._step(token_ids[-1])
            all_lats.append(lats)
            next_id = _sample(logits, temperature, top_k, unk_id=0)
            token_ids.append(next_id)

        t_wall = time.perf_counter() - t_wall0
        text   = sp.decode(token_ids)

        # Average per-component latencies
        def avg(key): return sum(d[key] for d in all_lats) / len(all_lats)
        summary = {k: avg(k) for k in all_lats[0]}
        summary['total_us']   = sum(summary.values())
        summary['tok_per_sec'] = max_new_tokens / t_wall
        summary['wall_s']      = t_wall

        return text, summary


# ── Streamlit page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="KR260 Transformer",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ KR260 Transformer — FPGA vs CPU")
if BITSTREAM:
    st.success(f"Bitstream loaded: `{os.path.basename(BITSTREAM)}`", icon="✅")
else:
    st.warning("No bitstream found — software mode only", icon="⚠️")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Generation settings")
    prompt = st.text_area(
        "Prompt",
        value="The history of artificial intelligence",
        height=80,
    )
    max_tokens   = st.slider("New tokens",       min_value=20,  max_value=400, value=100, step=10)
    temperature  = st.slider("Temperature",      min_value=0.1, max_value=2.0, value=0.8, step=0.05)
    top_k        = st.slider("Top-k",            min_value=1,   max_value=100, value=40,  step=1)
    run_fpga     = st.checkbox("Run FPGA mode",  value=(BITSTREAM is not None))
    run_cpu      = st.checkbox("Run CPU mode",   value=True)
    go           = st.button("▶ Generate", type="primary", use_container_width=True)

# ── Load resources ────────────────────────────────────────────────────────────
with st.spinner("Loading weights..."):
    sp        = get_sp()
    weights   = get_weights()
    pynq_ips  = get_pynq_ips() if run_fpga else None

# ── Results placeholders ──────────────────────────────────────────────────────
col_fpga, col_cpu = st.columns(2)

with col_fpga:
    st.subheader("🔴 FPGA  (PL: MHA attention + WQ/WK/WV/WO; FFN in numpy)")
    fpga_text_ph  = st.empty()
    fpga_stats_ph = st.empty()

with col_cpu:
    st.subheader("🔵 CPU  (numpy only)")
    cpu_text_ph   = st.empty()
    cpu_stats_ph  = st.empty()

chart_ph   = st.empty()
metrics_ph = st.empty()

_COMP_KEYS   = ['embed_us', 'proj_us', 'attn_us', 'ffn_us', 'lm_head_us']
_COMP_LABELS = ['Embed', 'QKV proj', 'Attention', 'FFN', 'LM head']

def _render_stats(ph, summary: dict, mode: str):
    """Render a clean per-component dataframe into placeholder ph."""
    import pandas as pd
    rows = []
    for key, label in zip(_COMP_KEYS, _COMP_LABELS):
        rows.append({'Component': label, 'µs / token': round(summary[key], 1)})
    rows.append({'Component': '── Total ──', 'µs / token': round(summary['total_us'], 1)})
    df = pd.DataFrame(rows).set_index('Component')
    ph.dataframe(df, use_container_width=True)

# ── On button press ───────────────────────────────────────────────────────────
if go:
    results = {}

    if run_fpga:
        if pynq_ips is None and BITSTREAM is not None:
            col_fpga.warning("PYNQ failed to load — skipping FPGA run.")
        else:
            with col_fpga:
                with st.spinner("Running FPGA inference..."):
                    eng = InferenceEngine('fpga', weights, sp, pynq_ips)
                    text, stats = eng.generate(prompt, max_tokens, temperature, top_k)
                fpga_text_ph.markdown(
                    f'<div style="background:#1a1a2e;padding:12px;border-radius:6px;'
                    f'font-family:monospace;font-size:0.85rem;white-space:pre-wrap">'
                    f'{text}</div>', unsafe_allow_html=True)
                _render_stats(fpga_stats_ph, stats, 'fpga')
                results['fpga'] = stats

    if run_cpu:
        with col_cpu:
            with st.spinner("Running CPU inference..."):
                eng = InferenceEngine('cpu', weights, sp, pynq_ips=None)
                text, stats = eng.generate(prompt, max_tokens, temperature, top_k)
            cpu_text_ph.markdown(
                f'<div style="background:#0d1f0d;padding:12px;border-radius:6px;'
                f'font-family:monospace;font-size:0.85rem;white-space:pre-wrap">'
                f'{text}</div>', unsafe_allow_html=True)
            _render_stats(cpu_stats_ph, stats, 'cpu')
            results['cpu'] = stats

    # ── Comparison charts (only when both modes ran) ──────────────────────────
    if len(results) == 2:
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fpga_s = results['fpga']
        cpu_s  = results['cpu']

        attn_speedup  = cpu_s['attn_us']  / max(fpga_s['attn_us'],  0.01)
        total_speedup = cpu_s['total_us'] / max(fpga_s['total_us'], 0.01)

        # ── Top metric strip ─────────────────────────────────────────────────
        with metrics_ph.container():
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("FPGA throughput",    f"{fpga_s['tok_per_sec']:.1f} tok/s")
            m2.metric("CPU throughput",     f"{cpu_s['tok_per_sec']:.1f} tok/s")
            m3.metric("Attention speedup",  f"{attn_speedup:.1f}×",
                      delta="FPGA wins" if attn_speedup > 1 else "CPU wins",
                      delta_color="normal" if attn_speedup > 1 else "inverse")
            m4.metric("End-to-end speedup", f"{total_speedup:.2f}×")
            m5.metric("FPGA attention",     f"{fpga_s['attn_us']:.0f} µs",
                      delta=f"vs {cpu_s['attn_us']:.0f} µs CPU",
                      delta_color="off")

        with chart_ph.container():
            # ── Per-component grid: 3 columns × 2 rows ───────────────────────
            # Row 1: Embed | QKV proj | Attention
            # Row 2: FFN   | LM head  | Total
            all_keys   = _COMP_KEYS + ['total_us']
            all_labels = _COMP_LABELS + ['Total']

            FPGA_COL = '#e05252'
            CPU_COL  = '#5283e0'

            fig, axes = plt.subplots(2, 3, figsize=(12, 6))
            fig.patch.set_facecolor('#0e1117')
            axes_flat = axes.flatten()

            for i, (key, label) in enumerate(zip(all_keys, all_labels)):
                ax = axes_flat[i]
                fpga_val = fpga_s[key]
                cpu_val  = cpu_s[key]
                speedup  = cpu_val / max(fpga_val, 0.01)

                bars = ax.bar(['FPGA', 'CPU'], [fpga_val, cpu_val],
                              color=[FPGA_COL, CPU_COL], width=0.5, zorder=3)

                # Value labels on top of each bar
                for bar, val in zip(bars, [fpga_val, cpu_val]):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() * 1.04,
                            f'{val:.1f}', ha='center', va='bottom',
                            color='white', fontsize=9, fontweight='bold')

                ax.set_title(label, color='white', fontsize=11, fontweight='bold', pad=6)
                ax.set_ylabel('µs / token', color='#aaaaaa', fontsize=8)
                ax.set_facecolor('#1a1a2e')
                ax.tick_params(colors='white', labelsize=9)
                ax.spines[:].set_color('#333355')
                ax.yaxis.set_major_formatter(
                    matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.0f}'))
                ax.set_ylim(0, max(fpga_val, cpu_val) * 1.25 + 0.1)
                ax.grid(axis='y', color='#333355', linestyle='--', linewidth=0.5, zorder=0)

                # Speedup badge in bottom-right of each mini chart
                badge_color = FPGA_COL if speedup >= 1 else CPU_COL
                ax.text(0.97, 0.06, f'{speedup:.1f}× {"FPGA" if speedup >= 1 else "CPU"}',
                        transform=ax.transAxes, ha='right', va='bottom',
                        color=badge_color, fontsize=8, fontweight='bold')

            plt.tight_layout(pad=2.0)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # ── Summary table ────────────────────────────────────────────────
            st.markdown("#### Summary")
            rows_tbl = []
            for key, label in zip(_COMP_KEYS, _COMP_LABELS):
                spd = cpu_s[key] / max(fpga_s[key], 0.01)
                rows_tbl.append({
                    'Component': label,
                    'FPGA µs':   round(fpga_s[key], 1),
                    'CPU µs':    round(cpu_s[key],  1),
                    'Speedup ×': round(spd, 2),
                    'Winner':    '🔴 FPGA' if spd >= 1 else '🔵 CPU',
                })
            rows_tbl.append({
                'Component': 'TOTAL',
                'FPGA µs':   round(fpga_s['total_us'], 1),
                'CPU µs':    round(cpu_s['total_us'],  1),
                'Speedup ×': round(total_speedup, 2),
                'Winner':    '🔴 FPGA' if total_speedup >= 1 else '🔵 CPU',
            })
            st.dataframe(
                pd.DataFrame(rows_tbl).set_index('Component'),
                use_container_width=True,
            )

    elif len(results) == 1:
        mode = list(results.keys())[0]
        s    = results[mode]
        with chart_ph.container():
            st.info(f"Run both modes to see the comparison chart.  "
                    f"Current ({mode}): **{s['tok_per_sec']:.1f} tok/s**, "
                    f"attention {s['attn_us']:.1f} µs/token")
