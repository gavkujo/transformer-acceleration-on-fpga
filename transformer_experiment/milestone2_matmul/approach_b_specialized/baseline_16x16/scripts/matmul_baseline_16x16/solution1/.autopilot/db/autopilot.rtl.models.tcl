set SynModuleInfo {
  {SRCNAME matmul MODELNAME matmul RTLNAME matmul IS_TOP 1
    SUBMODULES {
      {MODELNAME matmul_mul_8s_8s_16_1_1 RTLNAME matmul_mul_8s_8s_16_1_1 BINDTYPE op TYPE mul IMPL auto LATENCY 0 ALLOW_PRAGMA 1}
      {MODELNAME matmul_mac_muladd_8s_8s_16s_17_4_1 RTLNAME matmul_mac_muladd_8s_8s_16s_17_4_1 BINDTYPE op TYPE all IMPL dsp_slice LATENCY 3}
      {MODELNAME matmul_gmem0_m_axi RTLNAME matmul_gmem0_m_axi BINDTYPE interface TYPE adapter IMPL m_axi}
      {MODELNAME matmul_gmem1_m_axi RTLNAME matmul_gmem1_m_axi BINDTYPE interface TYPE adapter IMPL m_axi}
      {MODELNAME matmul_gmem2_m_axi RTLNAME matmul_gmem2_m_axi BINDTYPE interface TYPE adapter IMPL m_axi}
      {MODELNAME matmul_control_s_axi RTLNAME matmul_control_s_axi BINDTYPE interface TYPE interface_s_axilite}
      {MODELNAME matmul_flow_control_loop_pipe RTLNAME matmul_flow_control_loop_pipe BINDTYPE interface TYPE internal_upc_flow_control INSTNAME matmul_flow_control_loop_pipe_U}
    }
  }
}
