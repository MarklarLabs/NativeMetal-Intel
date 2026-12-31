; SPDX-License-Identifier: BSD-2-Clause-Patent
; TBDR emulation AIR fixture covering:
;   1. Cross-draw multi-RT framebuffer fetch ([[color(0)]] + [[color(2)]])
;   2. Raster Order Group ([[raster_order_group(0)]]) + same-draw FB fetch
;   3. Dual-source blend fragment output ([[color(0), index(0)]] + [[color(0), index(1)]])
;   4. Fragment-stage Imageblock (by-value [[imageblock_data]] and pointer read/write)
;   5. Pure per-pixel Tile Shader (eligible for _3D full-screen Fragment fast path)
;   6. SLM/barrier Imageblock Tile Shader (requires GPGPU L3 Tile Backing Buffer path)

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-n8:16:32"
target triple = "air64-apple-macosx15.0.0"

%struct.DualSrcOut = type { <4 x float>, <4 x float> }
%struct.FragIbData = type { <4 x float> }

declare <4 x float> @air.imageblock_read.v4f32(ptr addrspace(4), <2 x i32>) local_unnamed_addr
declare void @air.imageblock_write.v4f32(ptr addrspace(4), <4 x float>, <2 x i32>) local_unnamed_addr
declare void @air.wg.barrier(i32, i32) local_unnamed_addr

; 1. Cross-draw Framebuffer Fetch reading [[color(0)]] and [[color(2)]].
define <4 x float> @fs_cross_draw_fb_fetch(<4 x float> %c0, <4 x float> %c2) local_unnamed_addr {
entry:
  %sum = fadd <4 x float> %c0, %c2
  %half = fmul <4 x float> %sum, <float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01>
  ret <4 x float> %half
}

; 2. Raster Order Group (ROG) fragment shader with ordered buffer + [[color(0)]] RMW.
define <4 x float> @fs_rog_interlock(<4 x float> %prev, ptr addrspace(1) %rog_buf) local_unnamed_addr {
entry:
  %v = load float, ptr addrspace(1) %rog_buf, align 4
  %v1 = fadd float %v, 1.000000e+00
  store float %v1, ptr addrspace(1) %rog_buf, align 4
  %scale = insertelement <4 x float> poison, float %v1, i32 0
  %splat = shufflevector <4 x float> %scale, <4 x float> poison, <4 x i32> zeroinitializer
  %out = fadd <4 x float> %prev, %splat
  ret <4 x float> %out
}

; 3. Dual-source blend fragment shader writing color(0) index(0) and index(1).
define %struct.DualSrcOut @fs_dual_src_blend(<4 x float> %in_col) local_unnamed_addr {
entry:
  %c1 = fsub <4 x float> <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00>, %in_col
  %s0 = insertvalue %struct.DualSrcOut poison, <4 x float> %in_col, 0
  %s1 = insertvalue %struct.DualSrcOut %s0, <4 x float> %c1, 1
  ret %struct.DualSrcOut %s1
}

; 4a. Fragment-stage by-value [[imageblock_data]] shader.
define <4 x float> @fs_imageblock_byval(%struct.FragIbData %ib_data) local_unnamed_addr {
entry:
  %c = extractvalue %struct.FragIbData %ib_data, 0
  %scaled = fmul <4 x float> %c, <float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 1.000000e+00>
  ret <4 x float> %scaled
}

; 4b. Fragment-stage explicit imageblock pointer shader.
define <4 x float> @fs_imageblock_ptr(ptr addrspace(4) %ib, <4 x float> %pos) local_unnamed_addr {
entry:
  %px = fptoui <4 x float> %pos to <4 x i32>
  %xy = shufflevector <4 x i32> %px, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %val = call <4 x float> @air.imageblock_read.v4f32(ptr addrspace(4) %ib, <2 x i32> %xy)
  %out = fadd <4 x float> %val, <float 2.500000e-01, float 2.500000e-01, float 2.500000e-01, float 0.000000e+00>
  call void @air.imageblock_write.v4f32(ptr addrspace(4) %ib, <4 x float> %out, <2 x i32> %xy)
  ret <4 x float> %out
}

; 5. Pure per-pixel Tile Shader (no SLM, no barrier, no imageblock -> auto 3D fast path).
define void @tile_pure_per_pixel(<2 x i32> %gid, ptr addrspace(1) %out_buf) local_unnamed_addr {
entry:
  %x = extractelement <2 x i32> %gid, i32 0
  %y = extractelement <2 x i32> %gid, i32 1
  %row = shl i32 %y, 4
  %idx = add i32 %row, %x
  %zidx = zext i32 %idx to i64
  %gep = getelementptr inbounds float, ptr addrspace(1) %out_buf, i64 %zidx
  %fx = uitofp i32 %idx to float
  store float %fx, ptr addrspace(1) %gep, align 4
  ret void
}

; 6. SLM/barrier Imageblock Tile Shader (requires GPGPU L3 Tile Backing Buffer path).
define void @tile_slm_imageblock_barrier(ptr addrspace(4) %imgblk, <2 x i32> %tpos, ptr addrspace(1) %out_buf) local_unnamed_addr {
entry:
  %px = call <4 x float> @air.imageblock_read.v4f32(ptr addrspace(4) %imgblk, <2 x i32> %tpos)
  call void @air.wg.barrier(i32 2, i32 1)
  %scaled = fmul <4 x float> %px, <float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 1.000000e+00>
  call void @air.imageblock_write.v4f32(ptr addrspace(4) %imgblk, <4 x float> %scaled, <2 x i32> %tpos)
  %x = extractelement <2 x i32> %tpos, i32 0
  %zidx = zext i32 %x to i64
  %gep = getelementptr inbounds <4 x float>, ptr addrspace(1) %out_buf, i64 %zidx
  store <4 x float> %scaled, ptr addrspace(1) %gep, align 16
  ret void
}

!air.fragment = !{!10, !20, !30, !40, !50}
!air.tile = !{!60, !70}

!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}

; 1. fs_cross_draw_fb_fetch
!10 = !{ptr @fs_cross_draw_fb_fetch, !1, !11}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"c0"}
!13 = !{i32 1, !"air.render_target", i32 2, !"air.arg_type_name", !"float4", !"air.arg_name", !"c2"}

; 2. fs_rog_interlock
!20 = !{ptr @fs_rog_interlock, !1, !21}
!21 = !{!22, !23}
!22 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"prev"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.raster_order_group", i32 0, !"air.arg_type_name", !"float*"}

; 3. fs_dual_src_blend
!30 = !{ptr @fs_dual_src_blend, !31, !34}
!31 = !{!32, !33}
!32 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!33 = !{!"air.render_target", i32 0, i32 1, !"air.arg_type_name", !"float4"}
!34 = !{!35}
!35 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.perspective", !"air.arg_type_name", !"float4"}

; 4a. fs_imageblock_byval
!40 = !{ptr @fs_imageblock_byval, !1, !41}
!41 = !{!42}
!42 = !{i32 0, !"air.imageblock_data", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"FragIbData"}

; 4b. fs_imageblock_ptr
!50 = !{ptr @fs_imageblock_ptr, !1, !51}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.imageblock", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<float4, layout_explicit>"}
!53 = !{i32 1, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4"}

; 5. tile_pure_per_pixel
!60 = !{ptr @tile_pure_per_pixel, !61, !62}
!61 = !{}
!62 = !{!63, !64}
!63 = !{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2"}
!64 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float*"}

; 6. tile_slm_imageblock_barrier
!70 = !{ptr @tile_slm_imageblock_barrier, !61, !71, !75}
!71 = !{!72, !73, !74}
!72 = !{i32 0, !"air.imageblock", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<float4, layout_explicit>"}
!73 = !{i32 1, !"air.thread_position_in_tile", !"air.arg_type_name", !"uint2"}
!74 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4*"}
!75 = !{!"air.reqd_workgroup_size", i32 16, i32 16, i32 1}
