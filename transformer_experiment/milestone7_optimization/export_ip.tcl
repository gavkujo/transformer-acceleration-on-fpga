# Export synthesized M7 IP to Vivado IP catalog format
# Run AFTER synthesis: vitis_hls -f proj_int4_sparse.tcl
# Then:             vitis_hls -f export_ip.tcl

open_project proj_int4_sparse
open_solution solution1

export_design -rtl verilog -format ip_catalog \
    -output ip_repo/int4_sparse_attention \
    -description "INT4 Block-Sparse Multi-Head Attention (W=8, H=4, D=32)" \
    -vendor "garv" \
    -library "hls" \
    -version "1.0" \
    -display_name "int4_sparse_attention"

puts ""
puts "=== IP Export Complete ==="
puts "IP catalog: [pwd]/ip_repo/int4_sparse_attention"
puts "Add this path in Vivado: Tools -> Settings -> IP -> Repository"

exit
