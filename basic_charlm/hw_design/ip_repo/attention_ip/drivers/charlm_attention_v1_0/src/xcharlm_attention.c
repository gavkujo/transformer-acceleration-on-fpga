// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
/***************************** Include Files *********************************/
#include "xcharlm_attention.h"

/************************** Function Implementation *************************/
#ifndef __linux__
int XCharlm_attention_CfgInitialize(XCharlm_attention *InstancePtr, XCharlm_attention_Config *ConfigPtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(ConfigPtr != NULL);

    InstancePtr->Control_r_BaseAddress = ConfigPtr->Control_r_BaseAddress;
    InstancePtr->Control_BaseAddress = ConfigPtr->Control_BaseAddress;
    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;

    return XST_SUCCESS;
}
#endif

void XCharlm_attention_Start(XCharlm_attention *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL) & 0x80;
    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL, Data | 0x01);
}

u32 XCharlm_attention_IsDone(XCharlm_attention *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL);
    return (Data >> 1) & 0x1;
}

u32 XCharlm_attention_IsIdle(XCharlm_attention *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL);
    return (Data >> 2) & 0x1;
}

u32 XCharlm_attention_IsReady(XCharlm_attention *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL);
    // check ap_start to see if the pcore is ready for next input
    return !(Data & 0x1);
}

void XCharlm_attention_EnableAutoRestart(XCharlm_attention *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL, 0x80);
}

void XCharlm_attention_DisableAutoRestart(XCharlm_attention *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_AP_CTRL, 0);
}

void XCharlm_attention_Set_Q_token(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_Q_TOKEN_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_Q_TOKEN_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_Q_token(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_Q_TOKEN_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_Q_TOKEN_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_K_token(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_TOKEN_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_TOKEN_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_K_token(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_TOKEN_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_TOKEN_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_V_token(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_TOKEN_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_TOKEN_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_V_token(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_TOKEN_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_TOKEN_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_K_cache(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_CACHE_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_CACHE_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_K_cache(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_CACHE_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_K_CACHE_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_V_cache(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_CACHE_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_CACHE_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_V_cache(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_CACHE_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_V_CACHE_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_Out_r(XCharlm_attention *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_OUT_R_DATA, (u32)(Data));
    XCharlm_attention_WriteReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_OUT_R_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_attention_Get_Out_r(XCharlm_attention *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_OUT_R_DATA);
    Data += (u64)XCharlm_attention_ReadReg(InstancePtr->Control_r_BaseAddress, XCHARLM_ATTENTION_CONTROL_R_ADDR_OUT_R_DATA + 4) << 32;
    return Data;
}

void XCharlm_attention_Set_cache_len(XCharlm_attention *InstancePtr, u32 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_CACHE_LEN_DATA, Data);
}

u32 XCharlm_attention_Get_cache_len(XCharlm_attention *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_CACHE_LEN_DATA);
    return Data;
}

void XCharlm_attention_InterruptGlobalEnable(XCharlm_attention *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_GIE, 1);
}

void XCharlm_attention_InterruptGlobalDisable(XCharlm_attention *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_GIE, 0);
}

void XCharlm_attention_InterruptEnable(XCharlm_attention *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_IER);
    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_IER, Register | Mask);
}

void XCharlm_attention_InterruptDisable(XCharlm_attention *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_IER);
    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_IER, Register & (~Mask));
}

void XCharlm_attention_InterruptClear(XCharlm_attention *InstancePtr, u32 Mask) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_attention_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_ISR, Mask);
}

u32 XCharlm_attention_InterruptGetEnabled(XCharlm_attention *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_IER);
}

u32 XCharlm_attention_InterruptGetStatus(XCharlm_attention *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XCharlm_attention_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_ATTENTION_CONTROL_ADDR_ISR);
}

