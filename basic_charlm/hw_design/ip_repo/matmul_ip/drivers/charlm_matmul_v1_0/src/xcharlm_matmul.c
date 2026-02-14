// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
/***************************** Include Files *********************************/
#include "xcharlm_matmul.h"

/************************** Function Implementation *************************/
#ifndef __linux__
int XCharlm_matmul_CfgInitialize(XCharlm_matmul *InstancePtr, XCharlm_matmul_Config *ConfigPtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(ConfigPtr != NULL);

    InstancePtr->Control_BaseAddress = ConfigPtr->Control_BaseAddress;
    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;

    return XST_SUCCESS;
}
#endif

void XCharlm_matmul_Start(XCharlm_matmul *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL) & 0x80;
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL, Data | 0x01);
}

u32 XCharlm_matmul_IsDone(XCharlm_matmul *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL);
    return (Data >> 1) & 0x1;
}

u32 XCharlm_matmul_IsIdle(XCharlm_matmul *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL);
    return (Data >> 2) & 0x1;
}

u32 XCharlm_matmul_IsReady(XCharlm_matmul *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL);
    // check ap_start to see if the pcore is ready for next input
    return !(Data & 0x1);
}

void XCharlm_matmul_EnableAutoRestart(XCharlm_matmul *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL, 0x80);
}

void XCharlm_matmul_DisableAutoRestart(XCharlm_matmul *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_AP_CTRL, 0);
}

void XCharlm_matmul_Set_X(XCharlm_matmul *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_X_DATA, (u32)(Data));
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_X_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_matmul_Get_X(XCharlm_matmul *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_X_DATA);
    Data += (u64)XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_X_DATA + 4) << 32;
    return Data;
}

void XCharlm_matmul_Set_W_load(XCharlm_matmul *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_W_LOAD_DATA, (u32)(Data));
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_W_LOAD_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_matmul_Get_W_load(XCharlm_matmul *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_W_LOAD_DATA);
    Data += (u64)XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_W_LOAD_DATA + 4) << 32;
    return Data;
}

void XCharlm_matmul_Set_Y(XCharlm_matmul *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_Y_DATA, (u32)(Data));
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_Y_DATA + 4, (u32)(Data >> 32));
}

u64 XCharlm_matmul_Get_Y(XCharlm_matmul *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_Y_DATA);
    Data += (u64)XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_Y_DATA + 4) << 32;
    return Data;
}

void XCharlm_matmul_Set_mode(XCharlm_matmul *InstancePtr, u32 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_MODE_DATA, Data);
}

u32 XCharlm_matmul_Get_mode(XCharlm_matmul *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_MODE_DATA);
    return Data;
}

void XCharlm_matmul_InterruptGlobalEnable(XCharlm_matmul *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_GIE, 1);
}

void XCharlm_matmul_InterruptGlobalDisable(XCharlm_matmul *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_GIE, 0);
}

void XCharlm_matmul_InterruptEnable(XCharlm_matmul *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_IER);
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_IER, Register | Mask);
}

void XCharlm_matmul_InterruptDisable(XCharlm_matmul *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_IER);
    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_IER, Register & (~Mask));
}

void XCharlm_matmul_InterruptClear(XCharlm_matmul *InstancePtr, u32 Mask) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XCharlm_matmul_WriteReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_ISR, Mask);
}

u32 XCharlm_matmul_InterruptGetEnabled(XCharlm_matmul *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_IER);
}

u32 XCharlm_matmul_InterruptGetStatus(XCharlm_matmul *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XCharlm_matmul_ReadReg(InstancePtr->Control_BaseAddress, XCHARLM_MATMUL_CONTROL_ADDR_ISR);
}

