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
#include "xcharlm_matmul.h"

extern XCharlm_matmul_Config XCharlm_matmul_ConfigTable[];

#ifdef SDT
XCharlm_matmul_Config *XCharlm_matmul_LookupConfig(UINTPTR BaseAddress) {
	XCharlm_matmul_Config *ConfigPtr = NULL;

	int Index;

	for (Index = (u32)0x0; XCharlm_matmul_ConfigTable[Index].Name != NULL; Index++) {
		if (!BaseAddress || XCharlm_matmul_ConfigTable[Index].Control_BaseAddress == BaseAddress) {
			ConfigPtr = &XCharlm_matmul_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XCharlm_matmul_Initialize(XCharlm_matmul *InstancePtr, UINTPTR BaseAddress) {
	XCharlm_matmul_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XCharlm_matmul_LookupConfig(BaseAddress);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XCharlm_matmul_CfgInitialize(InstancePtr, ConfigPtr);
}
#else
XCharlm_matmul_Config *XCharlm_matmul_LookupConfig(u16 DeviceId) {
	XCharlm_matmul_Config *ConfigPtr = NULL;

	int Index;

	for (Index = 0; Index < XPAR_XCHARLM_MATMUL_NUM_INSTANCES; Index++) {
		if (XCharlm_matmul_ConfigTable[Index].DeviceId == DeviceId) {
			ConfigPtr = &XCharlm_matmul_ConfigTable[Index];
			break;
		}
	}

	return ConfigPtr;
}

int XCharlm_matmul_Initialize(XCharlm_matmul *InstancePtr, u16 DeviceId) {
	XCharlm_matmul_Config *ConfigPtr;

	Xil_AssertNonvoid(InstancePtr != NULL);

	ConfigPtr = XCharlm_matmul_LookupConfig(DeviceId);
	if (ConfigPtr == NULL) {
		InstancePtr->IsReady = 0;
		return (XST_DEVICE_NOT_FOUND);
	}

	return XCharlm_matmul_CfgInitialize(InstancePtr, ConfigPtr);
}
#endif

#endif

