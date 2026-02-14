// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
// control_r
// 0x00 : reserved
// 0x04 : reserved
// 0x08 : reserved
// 0x0c : reserved
// 0x10 : Data signal of Q_token
//        bit 31~0 - Q_token[31:0] (Read/Write)
// 0x14 : Data signal of Q_token
//        bit 31~0 - Q_token[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of K_token
//        bit 31~0 - K_token[31:0] (Read/Write)
// 0x20 : Data signal of K_token
//        bit 31~0 - K_token[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of V_token
//        bit 31~0 - V_token[31:0] (Read/Write)
// 0x2c : Data signal of V_token
//        bit 31~0 - V_token[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of K_cache
//        bit 31~0 - K_cache[31:0] (Read/Write)
// 0x38 : Data signal of K_cache
//        bit 31~0 - K_cache[63:32] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of V_cache
//        bit 31~0 - V_cache[31:0] (Read/Write)
// 0x44 : Data signal of V_cache
//        bit 31~0 - V_cache[63:32] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of Out_r
//        bit 31~0 - Out_r[31:0] (Read/Write)
// 0x50 : Data signal of Out_r
//        bit 31~0 - Out_r[63:32] (Read/Write)
// 0x54 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XCHARLM_ATTENTION_CONTROL_R_ADDR_Q_TOKEN_DATA 0x10
#define XCHARLM_ATTENTION_CONTROL_R_BITS_Q_TOKEN_DATA 64
#define XCHARLM_ATTENTION_CONTROL_R_ADDR_K_TOKEN_DATA 0x1c
#define XCHARLM_ATTENTION_CONTROL_R_BITS_K_TOKEN_DATA 64
#define XCHARLM_ATTENTION_CONTROL_R_ADDR_V_TOKEN_DATA 0x28
#define XCHARLM_ATTENTION_CONTROL_R_BITS_V_TOKEN_DATA 64
#define XCHARLM_ATTENTION_CONTROL_R_ADDR_K_CACHE_DATA 0x34
#define XCHARLM_ATTENTION_CONTROL_R_BITS_K_CACHE_DATA 64
#define XCHARLM_ATTENTION_CONTROL_R_ADDR_V_CACHE_DATA 0x40
#define XCHARLM_ATTENTION_CONTROL_R_BITS_V_CACHE_DATA 64
#define XCHARLM_ATTENTION_CONTROL_R_ADDR_OUT_R_DATA   0x4c
#define XCHARLM_ATTENTION_CONTROL_R_BITS_OUT_R_DATA   64

// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        bit 9  - interrupt (Read)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0 - enable ap_done interrupt (Read/Write)
//        bit 1 - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0 - ap_done (Read/TOW)
//        bit 1 - ap_ready (Read/TOW)
//        others - reserved
// 0x10 : Data signal of cache_len
//        bit 31~0 - cache_len[31:0] (Read/Write)
// 0x14 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL        0x00
#define XCHARLM_ATTENTION_CONTROL_ADDR_GIE            0x04
#define XCHARLM_ATTENTION_CONTROL_ADDR_IER            0x08
#define XCHARLM_ATTENTION_CONTROL_ADDR_ISR            0x0c
#define XCHARLM_ATTENTION_CONTROL_ADDR_CACHE_LEN_DATA 0x10
#define XCHARLM_ATTENTION_CONTROL_BITS_CACHE_LEN_DATA 32

