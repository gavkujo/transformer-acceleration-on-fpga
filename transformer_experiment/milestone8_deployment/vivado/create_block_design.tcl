# ============================================================================
# Milestone 8: Vivado Block Design — KR260 Transformer IP
# ============================================================================
#
# Creates a complete Zynq UltraScale+ block design for KR260 that:
#   1. Instantiates the KR260 PS (Zynq MPSoC) with proper presets
#   2. Adds the M7 int4_sparse_attention IP (vendor=garv)
#   3. Connects PS HP0 (S_AXI_HP0_FPD) → AXI SmartConnect → 6 m_axi data ports
#   4. Connects PS HPM0 (M_AXI_HPM0_FPD) → AXI Interconnect → s_axi_control
#   5. Generates HDL wrapper and runs synthesis + implementation + bitstream
#
# Usage (from any directory):
#   vivado -mode batch -source <path>/create_block_design.tcl
#
# Pre-requisites:
#   • M7 HLS IP exported to: milestone7_optimization/ip_repo/
#     Run: cd milestone7_optimization && vitis_hls -f export_ip.tcl
#   • Vivado 2024.2 with KR260 board files installed
#
# Outputs:
#   milestone8_deployment/vivado/vivado_project/  — Vivado project
#   milestone8_deployment/host/transformer_kr260.bit
#   milestone8_deployment/host/transformer_kr260.hwh
# ============================================================================

set SCRIPT_DIR  [file normalize [file dirname [info script]]]
set DESIGN_NAME "transformer_kr260"
set BD_NAME     "design_1"
set BOARD_PART  "xilinx.com:kr260_som:part0:1.1"
set PART        "xck26-sfvc784-2LV-c"

# export_design writes the IP catalog to the HLS project impl/ip/ dir
set IP_REPO  [file normalize "$SCRIPT_DIR/../../milestone7_optimization/proj_int4_sparse/solution1/impl/ip"]
set PROJ_DIR [file normalize "$SCRIPT_DIR/vivado_project"]
set OUT_DIR  [file normalize "$SCRIPT_DIR/../host"]

puts "INFO: IP repo  : $IP_REPO"
puts "INFO: Proj dir : $PROJ_DIR"
puts "INFO: Out dir  : $OUT_DIR"

# Abort early if IP hasn't been exported yet
if {![file isdirectory $IP_REPO]} {
    puts "ERROR: IP repo not found at $IP_REPO"
    puts "       Run: cd milestone7_optimization && vitis_hls -f export_ip.tcl"
    exit 1
}

# ── Create project ────────────────────────────────────────────────────────────
puts "INFO: Creating Vivado project: $DESIGN_NAME"
create_project $DESIGN_NAME $PROJ_DIR -part $PART -force

# Board file gives KR260 DDR / MIO presets
set_property BOARD_PART $BOARD_PART [current_project]

# Add HLS-generated IP repository (vendor=garv, set in export_ip.tcl)
set_property IP_REPO_PATHS $IP_REPO [current_project]
update_ip_catalog

# ── Create block design ───────────────────────────────────────────────────────
puts "INFO: Creating block design: $BD_NAME"
create_bd_design $BD_NAME

# ── Zynq UltraScale+ MPSoC ───────────────────────────────────────────────────
puts "INFO: Adding Zynq MPSoC"
set zynq [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0]

# Apply KR260 board preset — configures DDR, MIO, PL clocks, M_AXI_HPM0_FPD
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
                    -config {apply_board_preset "1"} $zynq

# Ensure HPM0_FPD master port is enabled (PS → PL control traffic)
set_property CONFIG.PSU__USE__M_AXI_GP0 {1} $zynq
# Disable HPM1 — board preset enables it but we don't use it
set_property CONFIG.PSU__USE__M_AXI_GP1 {0} $zynq

# Enable HP0 slave port (PL → DDR DMA traffic from the 6 m_axi gmem ports)
# S_AXI_HP0_FPD = SAXIGP2 in UltraScale+ naming
set_property CONFIG.PSU__USE__S_AXI_GP2 {1} $zynq
set_property CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} $zynq

# PL clock 0 → 100 MHz (HLS target; actual Fmax 137 MHz so plenty of margin)
set_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} $zynq

# ── M7 HLS IP: int4_sparse_attention ─────────────────────────────────────────
# VLNV uses vendor=garv (as set in export_ip.tcl -vendor "garv")
puts "INFO: Adding int4_sparse_attention IP"
set hls_ip [create_bd_cell -type ip \
    -vlnv garv:hls:int4_sparse_attention:1.0 \
    int4_sparse_attention_0]

# ── AXI SmartConnect: 6 m_axi gmem ports → PS HP0 ───────────────────────────
puts "INFO: Adding AXI SmartConnect (6 SI → 1 MI)"
set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_0]
set_property CONFIG.NUM_SI {6} $sc
set_property CONFIG.NUM_MI {1} $sc

# ── AXI Interconnect: PS HPM0 → s_axi_control ───────────────────────────────
puts "INFO: Adding AXI Interconnect (control path)"
set axic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0]
set_property CONFIG.NUM_SI {1} $axic
set_property CONFIG.NUM_MI {1} $axic

# ── Processor System Reset ────────────────────────────────────────────────────
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0]

# ── Clock connections ─────────────────────────────────────────────────────────
# The Zynq PS AXI interface clock inputs (maxihpm0_fpd_aclk, saxihp0_fpd_aclk)
# must be driven by the same PL clock as all other AXI components.
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
               [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
               [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
               [get_bd_pins int4_sparse_attention_0/ap_clk] \
               [get_bd_pins smartconnect_0/aclk] \
               [get_bd_pins axi_interconnect_0/ACLK] \
               [get_bd_pins axi_interconnect_0/S00_ACLK] \
               [get_bd_pins axi_interconnect_0/M00_ACLK] \
               [get_bd_pins proc_sys_reset_0/slowest_sync_clk]

# maxihpm1_fpd_aclk only exists if HPM1 is still enabled by the board preset
# despite PSU__USE__M_AXI_GP1=0 above; connect it defensively if present
set hpm1_pin [get_bd_pins -quiet zynq_ultra_ps_e_0/maxihpm1_fpd_aclk]
if {[llength $hpm1_pin]} {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] $hpm1_pin
}

# ── Reset connections ─────────────────────────────────────────────────────────
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] \
               [get_bd_pins proc_sys_reset_0/ext_reset_in]

connect_bd_net [get_bd_pins proc_sys_reset_0/interconnect_aresetn] \
               [get_bd_pins smartconnect_0/aresetn] \
               [get_bd_pins axi_interconnect_0/ARESETN] \
               [get_bd_pins axi_interconnect_0/S00_ARESETN] \
               [get_bd_pins axi_interconnect_0/M00_ARESETN]

connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
               [get_bd_pins int4_sparse_attention_0/ap_rst_n]

# ── Control path: M_AXI_HPM0_FPD → axi_interconnect → s_axi_control ─────────
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_interconnect_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M00_AXI] \
                    [get_bd_intf_pins int4_sparse_attention_0/s_axi_control]

# ── Data path: 6 m_axi gmem ports → smartconnect → S_AXI_HP0_FPD ─────────────
# SmartConnect has a single aclk (already connected above); no per-port clocks
foreach {hls_port sc_port} {
    m_axi_gmem0 S00_AXI
    m_axi_gmem1 S01_AXI
    m_axi_gmem2 S02_AXI
    m_axi_gmem3 S03_AXI
    m_axi_gmem4 S04_AXI
    m_axi_gmem5 S05_AXI
} {
    connect_bd_intf_net \
        [get_bd_intf_pins int4_sparse_attention_0/$hls_port] \
        [get_bd_intf_pins smartconnect_0/$sc_port]
}

connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] \
                    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

# ── Address map ───────────────────────────────────────────────────────────────
puts "INFO: Configuring address map"

# AXI-Lite control registers — 0xA000_0000, 4 KB
assign_bd_address [get_bd_addr_segs {int4_sparse_attention_0/s_axi_control/Reg}] \
    -offset 0xA0000000 -range 4K

# HP0 DDR window — full 2 GB low DDR (PYNQ allocates buffers here)
# Segment name is SAXIGP2/HP0_DDR_LOW for UltraScale+ HP0
assign_bd_address [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW}] \
    -offset 0x00000000 -range 2G -quiet

# ── Validate and save ─────────────────────────────────────────────────────────
puts "INFO: Validating block design"
validate_bd_design

save_bd_design

# ── Generate HDL wrapper ──────────────────────────────────────────────────────
puts "INFO: Generating HDL wrapper"
# make_wrapper returns the path of the generated wrapper file (Vivado 2021+)
set wrapper_file [make_wrapper -files [get_files -norecurse *.bd] -top -fileset [get_filesets sources_1]]
add_files -norecurse $wrapper_file

# ── Set top ───────────────────────────────────────────────────────────────────
set_property top ${BD_NAME}_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ── Launch implementation ─────────────────────────────────────────────────────
puts "INFO: Launching synthesis → implementation → bitstream"
puts "      (This takes 20–40 minutes on a desktop machine)"

launch_runs synth_1 -jobs 8
wait_on_run synth_1

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# ── Report resources ──────────────────────────────────────────────────────────
open_run impl_1
report_utilization -file $PROJ_DIR/utilization_report.txt
report_timing_summary -file $PROJ_DIR/timing_report.txt
puts "INFO: Reports saved to $PROJ_DIR"

# ── Copy bitstream + HWH for PYNQ ─────────────────────────────────────────────
set bit_src  $PROJ_DIR/$DESIGN_NAME.runs/impl_1/${BD_NAME}_wrapper.bit
set hwh_src  $PROJ_DIR/$DESIGN_NAME.gen/sources_1/bd/$BD_NAME/hw_handoff/$BD_NAME.hwh
set out_dir  $OUT_DIR

if {[file exists $bit_src]} {
    file copy -force $bit_src $out_dir/transformer_kr260.bit
    puts "INFO: Bitstream → $out_dir/transformer_kr260.bit"
}
if {[file exists $hwh_src]} {
    file copy -force $hwh_src $out_dir/transformer_kr260.hwh
    puts "INFO: HWH       → $out_dir/transformer_kr260.hwh"
}

puts ""
puts "═══════════════════════════════════════════════════════"
puts " Build complete!"
puts " Bitstream : $out_dir/transformer_kr260.bit"
puts " HWH       : $out_dir/transformer_kr260.hwh"
puts ""
puts " Deploy to KR260:"
puts "   scp host/transformer_kr260.bit  xilinx@kr260-ip:~/transformer/"
puts "   scp host/transformer_kr260.hwh  xilinx@kr260-ip:~/transformer/"
puts "   scp host/*.py                   xilinx@kr260-ip:~/transformer/"
puts "   scp models/weights/             xilinx@kr260-ip:~/transformer/weights/"
puts ""
puts " Run on board:"
puts "   python character_lm_demo.py --bitstream transformer_kr260.bit"
puts "═══════════════════════════════════════════════════════"
