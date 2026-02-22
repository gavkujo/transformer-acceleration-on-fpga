; ModuleID = '/home/mlda/Desktop/Garv/transformer_experiment/milestone2_matmul/approach_b_specialized/baseline_16x16/scripts/matmul_baseline_16x16/solution1/.autopilot/db/a.g.ld.5.gdce.bc'
source_filename = "llvm-link"
target datalayout = "e-m:e-i64:64-i128:128-i256:256-i512:512-i1024:1024-i2048:2048-i4096:4096-n8:16:32:64-S128-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024"
target triple = "fpga64-xilinx-none"

; Function Attrs: inaccessiblemem_or_argmemonly noinline willreturn
define void @apatb_matmul_ir(i8* noalias nocapture nonnull readonly "fpga.decayed.dim.hint"="256" "maxi" %A, i8* noalias nocapture nonnull readonly "fpga.decayed.dim.hint"="256" "maxi" %B, i32* noalias nocapture nonnull "fpga.decayed.dim.hint"="256" "maxi" %C) local_unnamed_addr #0 {
entry:
  %0 = bitcast i8* %A to [256 x i8]*
  %A_copy = alloca [256 x i8], align 512
  %1 = bitcast i8* %B to [256 x i8]*
  %B_copy = alloca [256 x i8], align 512
  %2 = bitcast i32* %C to [256 x i32]*
  %C_copy = alloca [256 x i32], align 512
  call fastcc void @copy_in([256 x i8]* nonnull %0, [256 x i8]* nonnull align 512 %A_copy, [256 x i8]* nonnull %1, [256 x i8]* nonnull align 512 %B_copy, [256 x i32]* nonnull %2, [256 x i32]* nonnull align 512 %C_copy)
  call void @apatb_matmul_hw([256 x i8]* %A_copy, [256 x i8]* %B_copy, [256 x i32]* %C_copy)
  call void @copy_back([256 x i8]* %0, [256 x i8]* %A_copy, [256 x i8]* %1, [256 x i8]* %B_copy, [256 x i32]* %2, [256 x i32]* %C_copy)
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define internal fastcc void @copy_in([256 x i8]* noalias readonly, [256 x i8]* noalias align 512, [256 x i8]* noalias readonly, [256 x i8]* noalias align 512, [256 x i32]* noalias readonly, [256 x i32]* noalias align 512) unnamed_addr #1 {
entry:
  call fastcc void @onebyonecpy_hls.p0a256i8([256 x i8]* align 512 %1, [256 x i8]* %0)
  call fastcc void @onebyonecpy_hls.p0a256i8([256 x i8]* align 512 %3, [256 x i8]* %2)
  call fastcc void @onebyonecpy_hls.p0a256i32([256 x i32]* align 512 %5, [256 x i32]* %4)
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define internal fastcc void @onebyonecpy_hls.p0a256i8([256 x i8]* noalias align 512 %dst, [256 x i8]* noalias readonly %src) unnamed_addr #2 {
entry:
  %0 = icmp eq [256 x i8]* %dst, null
  %1 = icmp eq [256 x i8]* %src, null
  %2 = or i1 %0, %1
  br i1 %2, label %ret, label %copy

copy:                                             ; preds = %entry
  call void @arraycpy_hls.p0a256i8([256 x i8]* nonnull %dst, [256 x i8]* nonnull %src, i64 256)
  br label %ret

ret:                                              ; preds = %copy, %entry
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define void @arraycpy_hls.p0a256i8([256 x i8]* %dst, [256 x i8]* readonly %src, i64 %num) local_unnamed_addr #3 {
entry:
  %0 = icmp eq [256 x i8]* %src, null
  %1 = icmp eq [256 x i8]* %dst, null
  %2 = or i1 %1, %0
  br i1 %2, label %ret, label %copy

copy:                                             ; preds = %entry
  %for.loop.cond1 = icmp sgt i64 %num, 0
  br i1 %for.loop.cond1, label %for.loop.lr.ph, label %copy.split

for.loop.lr.ph:                                   ; preds = %copy
  br label %for.loop

for.loop:                                         ; preds = %for.loop, %for.loop.lr.ph
  %for.loop.idx2 = phi i64 [ 0, %for.loop.lr.ph ], [ %for.loop.idx.next, %for.loop ]
  %dst.addr = getelementptr [256 x i8], [256 x i8]* %dst, i64 0, i64 %for.loop.idx2
  %src.addr = getelementptr [256 x i8], [256 x i8]* %src, i64 0, i64 %for.loop.idx2
  %3 = load i8, i8* %src.addr, align 1
  store i8 %3, i8* %dst.addr, align 1
  %for.loop.idx.next = add nuw nsw i64 %for.loop.idx2, 1
  %exitcond = icmp ne i64 %for.loop.idx.next, %num
  br i1 %exitcond, label %for.loop, label %copy.split

copy.split:                                       ; preds = %for.loop, %copy
  br label %ret

ret:                                              ; preds = %copy.split, %entry
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define internal fastcc void @onebyonecpy_hls.p0a256i32([256 x i32]* noalias align 512 %dst, [256 x i32]* noalias readonly %src) unnamed_addr #2 {
entry:
  %0 = icmp eq [256 x i32]* %dst, null
  %1 = icmp eq [256 x i32]* %src, null
  %2 = or i1 %0, %1
  br i1 %2, label %ret, label %copy

copy:                                             ; preds = %entry
  call void @arraycpy_hls.p0a256i32([256 x i32]* nonnull %dst, [256 x i32]* nonnull %src, i64 256)
  br label %ret

ret:                                              ; preds = %copy, %entry
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define void @arraycpy_hls.p0a256i32([256 x i32]* %dst, [256 x i32]* readonly %src, i64 %num) local_unnamed_addr #3 {
entry:
  %0 = icmp eq [256 x i32]* %src, null
  %1 = icmp eq [256 x i32]* %dst, null
  %2 = or i1 %1, %0
  br i1 %2, label %ret, label %copy

copy:                                             ; preds = %entry
  %for.loop.cond1 = icmp sgt i64 %num, 0
  br i1 %for.loop.cond1, label %for.loop.lr.ph, label %copy.split

for.loop.lr.ph:                                   ; preds = %copy
  br label %for.loop

for.loop:                                         ; preds = %for.loop, %for.loop.lr.ph
  %for.loop.idx2 = phi i64 [ 0, %for.loop.lr.ph ], [ %for.loop.idx.next, %for.loop ]
  %dst.addr = getelementptr [256 x i32], [256 x i32]* %dst, i64 0, i64 %for.loop.idx2
  %src.addr = getelementptr [256 x i32], [256 x i32]* %src, i64 0, i64 %for.loop.idx2
  %3 = load i32, i32* %src.addr, align 4
  store i32 %3, i32* %dst.addr, align 4
  %for.loop.idx.next = add nuw nsw i64 %for.loop.idx2, 1
  %exitcond = icmp ne i64 %for.loop.idx.next, %num
  br i1 %exitcond, label %for.loop, label %copy.split

copy.split:                                       ; preds = %for.loop, %copy
  br label %ret

ret:                                              ; preds = %copy.split, %entry
  ret void
}

; Function Attrs: argmemonly noinline norecurse willreturn
define internal fastcc void @copy_out([256 x i8]* noalias, [256 x i8]* noalias readonly align 512, [256 x i8]* noalias, [256 x i8]* noalias readonly align 512, [256 x i32]* noalias, [256 x i32]* noalias readonly align 512) unnamed_addr #4 {
entry:
  call fastcc void @onebyonecpy_hls.p0a256i8([256 x i8]* %0, [256 x i8]* align 512 %1)
  call fastcc void @onebyonecpy_hls.p0a256i8([256 x i8]* %2, [256 x i8]* align 512 %3)
  call fastcc void @onebyonecpy_hls.p0a256i32([256 x i32]* %4, [256 x i32]* align 512 %5)
  ret void
}

declare void @apatb_matmul_hw([256 x i8]*, [256 x i8]*, [256 x i32]*)

; Function Attrs: argmemonly noinline norecurse willreturn
define internal fastcc void @copy_back([256 x i8]* noalias, [256 x i8]* noalias readonly align 512, [256 x i8]* noalias, [256 x i8]* noalias readonly align 512, [256 x i32]* noalias, [256 x i32]* noalias readonly align 512) unnamed_addr #4 {
entry:
  call fastcc void @onebyonecpy_hls.p0a256i32([256 x i32]* %4, [256 x i32]* align 512 %5)
  ret void
}

declare void @matmul_hw_stub(i8* noalias nocapture nonnull readonly, i8* noalias nocapture nonnull readonly, i32* noalias nocapture nonnull)

define void @matmul_hw_stub_wrapper([256 x i8]*, [256 x i8]*, [256 x i32]*) #5 {
entry:
  call void @copy_out([256 x i8]* null, [256 x i8]* %0, [256 x i8]* null, [256 x i8]* %1, [256 x i32]* null, [256 x i32]* %2)
  %3 = bitcast [256 x i8]* %0 to i8*
  %4 = bitcast [256 x i8]* %1 to i8*
  %5 = bitcast [256 x i32]* %2 to i32*
  call void @matmul_hw_stub(i8* %3, i8* %4, i32* %5)
  call void @copy_in([256 x i8]* null, [256 x i8]* %0, [256 x i8]* null, [256 x i8]* %1, [256 x i32]* null, [256 x i32]* %2)
  ret void
}

attributes #0 = { inaccessiblemem_or_argmemonly noinline willreturn "fpga.wrapper.func"="wrapper" }
attributes #1 = { argmemonly noinline norecurse willreturn "fpga.wrapper.func"="copyin" }
attributes #2 = { argmemonly noinline norecurse willreturn "fpga.wrapper.func"="onebyonecpy_hls" }
attributes #3 = { argmemonly noinline norecurse willreturn "fpga.wrapper.func"="arraycpy_hls" }
attributes #4 = { argmemonly noinline norecurse willreturn "fpga.wrapper.func"="copyout" }
attributes #5 = { "fpga.wrapper.func"="stub" }

!llvm.dbg.cu = !{}
!llvm.ident = !{!0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0, !0}
!llvm.module.flags = !{!1, !2, !3}
!blackbox_cfg = !{!4}

!0 = !{!"clang version 7.0.0 "}
!1 = !{i32 2, !"Dwarf Version", i32 4}
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{}
