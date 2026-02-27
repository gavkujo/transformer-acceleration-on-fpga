// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef XCHARLM_MATMUL_H
#define XCHARLM_MATMUL_H

#ifdef __cplusplus
extern "C" {
#endif

/***************************** Include Files *********************************/
#ifndef __linux__
#include "xil_types.h"
#include "xil_assert.h"
#include "xstatus.h"
#include "xil_io.h"
#else
#include <stdint.h>
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stddef.h>
#endif
#include "xcharlm_matmul_hw.h"

/**************************** Type Definitions ******************************/
#ifdef __linux__
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#else
typedef struct {
#ifdef SDT
    char *Name;
#else
    u16 DeviceId;
#endif
    u64 Control_BaseAddress;
} XCharlm_matmul_Config;
#endif

typedef struct {
    u64 Control_BaseAddress;
    u32 IsReady;
} XCharlm_matmul;

typedef u32 word_type;

/***************** Macros (Inline Functions) Definitions *********************/
#ifndef __linux__
#define XCharlm_matmul_WriteReg(BaseAddress, RegOffset, Data) \
    Xil_Out32((BaseAddress) + (RegOffset), (u32)(Data))
#define XCharlm_matmul_ReadReg(BaseAddress, RegOffset) \
    Xil_In32((BaseAddress) + (RegOffset))
#else
#define XCharlm_matmul_WriteReg(BaseAddress, RegOffset, Data) \
    *(volatile u32*)((BaseAddress) + (RegOffset)) = (u32)(Data)
#define XCharlm_matmul_ReadReg(BaseAddress, RegOffset) \
    *(volatile u32*)((BaseAddress) + (RegOffset))

#define Xil_AssertVoid(expr)    assert(expr)
#define Xil_AssertNonvoid(expr) assert(expr)

#define XST_SUCCESS             0
#define XST_DEVICE_NOT_FOUND    2
#define XST_OPEN_DEVICE_FAILED  3
#define XIL_COMPONENT_IS_READY  1
#endif

/************************** Function Prototypes *****************************/
#ifndef __linux__
#ifdef SDT
int XCharlm_matmul_Initialize(XCharlm_matmul *InstancePtr, UINTPTR BaseAddress);
XCharlm_matmul_Config* XCharlm_matmul_LookupConfig(UINTPTR BaseAddress);
#else
int XCharlm_matmul_Initialize(XCharlm_matmul *InstancePtr, u16 DeviceId);
XCharlm_matmul_Config* XCharlm_matmul_LookupConfig(u16 DeviceId);
#endif
int XCharlm_matmul_CfgInitialize(XCharlm_matmul *InstancePtr, XCharlm_matmul_Config *ConfigPtr);
#else
int XCharlm_matmul_Initialize(XCharlm_matmul *InstancePtr, const char* InstanceName);
int XCharlm_matmul_Release(XCharlm_matmul *InstancePtr);
#endif

void XCharlm_matmul_Start(XCharlm_matmul *InstancePtr);
u32 XCharlm_matmul_IsDone(XCharlm_matmul *InstancePtr);
u32 XCharlm_matmul_IsIdle(XCharlm_matmul *InstancePtr);
u32 XCharlm_matmul_IsReady(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_EnableAutoRestart(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_DisableAutoRestart(XCharlm_matmul *InstancePtr);

void XCharlm_matmul_Set_X(XCharlm_matmul *InstancePtr, u64 Data);
u64 XCharlm_matmul_Get_X(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_Set_W_load(XCharlm_matmul *InstancePtr, u64 Data);
u64 XCharlm_matmul_Get_W_load(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_Set_Y(XCharlm_matmul *InstancePtr, u64 Data);
u64 XCharlm_matmul_Get_Y(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_Set_mode(XCharlm_matmul *InstancePtr, u32 Data);
u32 XCharlm_matmul_Get_mode(XCharlm_matmul *InstancePtr);

void XCharlm_matmul_InterruptGlobalEnable(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_InterruptGlobalDisable(XCharlm_matmul *InstancePtr);
void XCharlm_matmul_InterruptEnable(XCharlm_matmul *InstancePtr, u32 Mask);
void XCharlm_matmul_InterruptDisable(XCharlm_matmul *InstancePtr, u32 Mask);
void XCharlm_matmul_InterruptClear(XCharlm_matmul *InstancePtr, u32 Mask);
u32 XCharlm_matmul_InterruptGetEnabled(XCharlm_matmul *InstancePtr);
u32 XCharlm_matmul_InterruptGetStatus(XCharlm_matmul *InstancePtr);

#ifdef __cplusplus
}
#endif

#endif
