// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.2 (64-bit)
// Tool Version Limit: 2024.11
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef __linux__

#include "xstatus.h"
#ifdef SDT
#include "xparameters.h"
#endif
#include "xcharlm_attention.h"

extern XCharlm_attention_Config XCharlm_attention_ConfigTable[];

#ifdef SDT
XCharlm_attention_Config *XCharlm_attention_LookupConfig(UINTPTR BaseAddress) {
	XCharlm_attention_Config *ConfigPtr = NULL;

	int Index;

	for (Index = (u32)0x0; XCharlm_attention_ConfigTable[Index].Name != NULL; Index++) {
		if (!BaseAddress || XCharlm_attention_ConfigTable[Index].Control_r_BaseAddress == BaseAddress) {
			ConfigPtr = &XCharlm_attention_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XCharlm_attention_Initialize(XCharlm_attention *InstancePtr, UINTPTR BaseAddress) {
	XCharlm_attention_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XCharlm_attention_LookupConfig(BaseAddress);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XCharlm_attention_CfgInitialize(InstancePtr, ConfigPtr);
}
#else
XCharlm_attention_Config *XCharlm_attention_LookupConfig(u16 DeviceId) {
	XCharlm_attention_Config *ConfigPtr = NULL;

	int Index;

	for (Index = 0; Index < XPAR_XCHARLM_ATTENTION_NUM_INSTANCES; Index++) {
		if (XCharlm_attention_ConfigTable[Index].DeviceId == DeviceId) {
			ConfigPtr = &XCharlm_attention_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XCharlm_attention_Initialize(XCharlm_attention *InstancePtr, u16 DeviceId) {
	XCharlm_attention_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XCharlm_attention_LookupConfig(DeviceId);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XCharlm_attention_CfgInitialize(InstancePtr, ConfigPtr);
}
#endif

#endif

