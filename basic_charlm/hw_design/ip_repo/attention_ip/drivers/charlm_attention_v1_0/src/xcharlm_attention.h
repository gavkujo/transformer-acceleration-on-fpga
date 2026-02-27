// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef XCHARLM_ATTENTION_H
#define XCHARLM_ATTENTION_H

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
#include "xcharlm_attention_hw.h"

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
    u64 Control_r_BaseAddress;
    u64 Control_BaseAddress;
} XCharlm_attention_Config;
#endif

typedef struct {
    u64 Control_r_BaseAddress;
    u64 Control_BaseAddress;
    u32 IsReady;
} XCharlm_attention;

typedef u32 word_type;

/***************** Macros (Inline Functions) Definitions *********************/
#ifndef __linux__
#define XCharlm_attention_WriteReg(BaseAddress, RegOffset, Data) \
    Xil_Out32((BaseAddress) + (RegOffset), (u32)(Data))
#define XCharlm_attention_ReadReg(BaseAddress, RegOffset) \
    Xil_In32((BaseAddress) + (RegOffset))
#else
#define XCharlm_attention_WriteReg(BaseAddress, RegOffset, Data) \
    *(volatile u32*)((BaseAddress) + (RegOffset)) = (u32)(Data)
#define XCharlm_attention_ReadReg(BaseAddress, RegOffset) \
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
int XCharlm_attention_Initialize(XCharlm_attention *InstancePtr, UINTPTR BaseAddress);
XCharlm_attention_Config* XCharlm_attention_LookupConfig(UINTPTR BaseAddress);
#else
int XCharlm_attention_Initialize(XCharlm_attention *InstancePtr, u16 DeviceId);
XCharlm_attention_Config* XCharlm_attention_LookupConfig(u16 DeviceId);
#endif
int XCharlm_attention_CfgInitialize(XCharlm_attention *InstancePtr, XCharlm_attention_Config *ConfigPtr);
#else
int XCharlm_attention_Initialize(XCharlm_attention *InstancePtr, const char* InstanceName);
int XCharlm_attention_Release(XCharlm_attention *InstancePtr);
#endif

void XCharlm_attention_Start(XCharlm_attention *InstancePtr);
u32 XCharlm_attention_IsDone(XCharlm_attention *InstancePtr);
u32 XCharlm_attention_IsIdle(XCharlm_attention *InstancePtr);
u32 XCharlm_attention_IsReady(XCharlm_attention *InstancePtr);
void XCharlm_attention_EnableAutoRestart(XCharlm_attention *InstancePtr);
void XCharlm_attention_DisableAutoRestart(XCharlm_attention *InstancePtr);

void XCharlm_attention_Set_Q_token(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_Q_token(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_K_token(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_K_token(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_V_token(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_V_token(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_K_cache(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_K_cache(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_V_cache(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_V_cache(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_Out_r(XCharlm_attention *InstancePtr, u64 Data);
u64 XCharlm_attention_Get_Out_r(XCharlm_attention *InstancePtr);
void XCharlm_attention_Set_cache_len(XCharlm_attention *InstancePtr, u32 Data);
u32 XCharlm_attention_Get_cache_len(XCharlm_attention *InstancePtr);

void XCharlm_attention_InterruptGlobalEnable(XCharlm_attention *InstancePtr);
void XCharlm_attention_InterruptGlobalDisable(XCharlm_attention *InstancePtr);
void XCharlm_attention_InterruptEnable(XCharlm_attention *InstancePtr, u32 Mask);
void XCharlm_attention_InterruptDisable(XCharlm_attention *InstancePtr, u32 Mask);
void XCharlm_attention_InterruptClear(XCharlm_attention *InstancePtr, u32 Mask);
u32 XCharlm_attention_InterruptGetEnabled(XCharlm_attention *InstancePtr);
u32 XCharlm_attention_InterruptGetStatus(XCharlm_attention *InstancePtr);

#ifdef __cplusplus
}
#endif

#endif
