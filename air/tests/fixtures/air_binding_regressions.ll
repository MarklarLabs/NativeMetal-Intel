; SPDX-License-Identifier: BSD-2-Clause-Patent
; Binding and texture-query cases that real shaders hit: writable argument buffers,
; null tests of buffer pointers in graphics stages, LOD queries and 1D level counts.

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
target triple = "air64-apple-macosx15.0.0"

%struct._texture_2d_t = type opaque
%struct._texture_2d_array_t = type opaque
%struct._texture_1d_t = type opaque
%struct._sampler_t = type opaque
%struct._texture_cube_t = type opaque
%struct.Args = type { i32 addrspace(1)* }
%"struct.metal::_imageblock_base" = type { i8 addrspace(4)* }

declare float @air.calculate_clamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x float>, i32)
declare float @air.calculate_unclamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x float>, i32)
declare { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(%struct._texture_cube_t addrspace(1)*, <2 x i32>, i32, i32, i32, i32)
declare i32 @air.get_array_size_texture_cube_array(%struct._texture_cube_t addrspace(1)*, i32)
declare i32 @air.get_num_mip_levels_texture_1d(%struct._texture_1d_t addrspace(1)*)
declare i32 @air.load.device_coherent.i32.p1i32(i32 addrspace(1)*)
declare void @air.store.device_coherent.i32.p1i32(i32, i32 addrspace(1)*)
declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)*, i32, i32, i32, i1)
declare i32 @air.atomic.global.cmpxchg.weak.i32(i32 addrspace(1)*, i32*, i32, i32, i32, i32, i1)
declare void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)*, <2 x i32>, <4 x float>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(%struct._texture_1d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, i32, i32, i32, i32)
declare <4 x half> @air.unpack.unorm.4x8.v4f16(i32)
declare i8 addrspace(4)* @air.imageblock_data(<2 x i32>, i32, i32)
declare void @air.write_imageblock_slice_to_texture_2d.i16.v4i32(%struct._texture_2d_t addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32)
declare void @air.write_imageblock_slice_to_texture_2d_array.i16.v4i8(%struct._texture_2d_array_t addrspace(1)*, i8 addrspace(4)*, i1, <2 x i16>, <2 x i16>, <2 x i16>, i32, i16, i1, i32)
declare void @air.block_read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x i32>, <2 x i32>, i32, i32, <4 x float>*, i8*, <2 x i32>)
declare void @air.block_read_texture_2d_array.v4f32(%struct._texture_2d_array_t addrspace(1)*, %struct._sampler_t addrspace(2)*, <2 x i32>, i32, <2 x i32>, i32, i32, <4 x float>*, i8*, <2 x i32>)
declare <3 x half> @air.quad_shuffle_and_fill_down.v3f16(<3 x half>, <3 x half>, i16)
declare float @air.quad_shuffle_and_fill_up.f32(float, float, i16, i16)
declare i8 @air.quad_shuffle_and_fill_down.u.i8(i8, i8, i16, i16)
declare i32 @air.get_thread_index_in_simdgroup.i32()
declare i32 @air.get_simdgroup_index_in_threadgroup.i32()
declare i32 @air.get_simdgroups_per_threadgroup.i32()
declare i32 @air.get_quadgroup_size.i32()
declare i32 @air.get_thread_index_in_quadgroup.i32()
declare i32 @air.get_quadgroup_index_in_threadgroup.i32()
declare i32 @air.get_quadgroups_per_threadgroup.i32()
declare i32 @air.min3.s.i32(i32, i32, i32)
declare i32 @air.min3.u.i32(i32, i32, i32)
declare i32 @air.max3.s.i32(i32, i32, i32)
declare i32 @air.max3.u.i32(i32, i32, i32)
declare i32 @air.addsat.u.i32(i32, i32)
declare i32 @air.addsat.s.i32(i32, i32)
declare i32 @air.subsat.u.i32(i32, i32)
declare i32 @air.subsat.s.i32(i32, i32)
declare i32 @air.get_num_samples.i32()
declare float @air.round.f32(float)
declare half @air.round.f16(half)
declare half @air.asin.f16(half)
declare half @air.acos.f16(half)
declare float @air.pow.f32(float, float)
declare void @llvm.assume(i1)
declare i1 @air.is_uniform.i32(i32)
declare bfloat @air.fmod.bf16(bfloat, bfloat)
declare bfloat @air.exp2.bf16(bfloat)
declare bfloat @air.tanh.bf16(bfloat)
declare bfloat @air.round.bf16(bfloat)
declare bfloat @air.sqrt.bf16(bfloat)
declare bfloat @air.fract.bf16(bfloat)
declare bfloat @air.tanpi.bf16(bfloat)
declare bfloat @air.copysign.bf16(bfloat, bfloat)
declare bfloat @air.ldexp.bf16(bfloat, i32)
declare bfloat @air.fdim.bf16(bfloat, bfloat)
declare bfloat @air.asin.bf16(bfloat)
declare bfloat @air.simd_sum.bf16(bfloat)
declare float @air.tanpi.f32(float)
declare i32 @air.quad_shuffle_up.i32(i32, i16)
declare i32 @air.quad_shuffle_down.i32(i32, i16)
declare i64 @air.quad_ballot(i1)
declare i1 @air.quad_any(i1)
declare i1 @air.quad_all(i1)
declare i1 @air.quad_is_first()
declare i32 @air.quad_broadcast_first.i32(i32)
declare i32 @air.quad_prefix_inclusive_sum.i32(i32)
declare float @air.quad_prefix_exclusive_product.f32(float)
declare i32 @air.mad_sat.s.i32(i32, i32, i32)
declare i16 @air.mad_sat.u.i16(i16, i16, i16)
declare i32 @air.mad_hi.s.i32(i32, i32, i32)
declare i16 @air.mad_hi.u.i16(i16, i16, i16)
declare i32 @air.hadd.s.i32(i32, i32)
declare i32 @air.rhadd.u.i32(i32, i32)
declare float @air.fract.f32(float)
declare half @air.fract.f16(half)
declare i16 @air.extract_bits.s.i16(i16, i32, i32)
declare i32 @air.extract_bits.u.i32(i32, i32, i32)
declare i16 @air.insert_bits.i16(i16, i16, i32, i32)
declare i8 @air.insert_bits.i8(i8, i8, i32, i32)
declare half @air.tanh.f16(half)
declare half @air.sinh.f16(half)
declare half @air.asinh.f16(half)
declare half @air.atanh.f16(half)
declare <2 x float> @air.get_sample_position.v2f32(i32)

define void @argbuf_write_kernel(%struct.Args addrspace(1)* %args, i64 addrspace(1)* %src, i32 addrspace(1)* %out) {
entry:
  %v = load i64, i64 addrspace(1)* %src, align 8
  %p = bitcast %struct.Args addrspace(1)* %args to i64 addrspace(1)*
  store i64 %v, i64 addrspace(1)* %p, align 8
  %back = load i64, i64 addrspace(1)* %p, align 8
  %lo = trunc i64 %back to i32
  store i32 %lo, i32 addrspace(1)* %out, align 4
  ret void
}

define <4 x float> @null_buffer_fs(float addrspace(1)* %buf) {
entry:
  %n = icmp eq float addrspace(1)* %buf, null
  %c = select i1 %n, float 1.0, float 0.0
  %r = insertelement <4 x float> undef, float %c, i32 0
  ret <4 x float> %r
}

define <4 x float> @lod_query_fs(<2 x float> %uv, %struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s) {
entry:
  %c = call float @air.calculate_clamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s, <2 x float> %uv, i32 0)
  %u = call float @air.calculate_unclamped_lod_texture_2d(%struct._texture_2d_t addrspace(1)* %t, %struct._sampler_t addrspace(2)* %s, <2 x float> %uv, i32 0)
  %r0 = insertelement <4 x float> undef, float %c, i32 0
  %r = insertelement <4 x float> %r0, float %u, i32 1
  ret <4 x float> %r
}

define void @mips_1d_kernel(%struct._texture_1d_t addrspace(1)* %t, i32 addrspace(1)* %out) {
entry:
  %n = call i32 @air.get_num_mip_levels_texture_1d(%struct._texture_1d_t addrspace(1)* %t)
  store i32 %n, i32 addrspace(1)* %out, align 4
  ret void
}

define void @cube_read_kernel(%struct._texture_cube_t addrspace(1)* %t, <4 x float> addrspace(1)* %out) {
entry:
  %r = call { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(%struct._texture_cube_t addrspace(1)* %t, <2 x i32> <i32 2, i32 1>, i32 2, i32 1, i32 0, i32 0)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %n = call i32 @air.get_array_size_texture_cube_array(%struct._texture_cube_t addrspace(1)* %t, i32 0)
  %f = uitofp i32 %n to float
  %w = insertelement <4 x float> %v, float %f, i32 3
  store <4 x float> %w, <4 x float> addrspace(1)* %out, align 16
  ret void
}

define void @coh_atomic_kernel(i32 addrspace(1)* %buf, i32 %tid) {
entry:
  %p = getelementptr inbounds i32, i32 addrspace(1)* %buf, i32 %tid
  %v = call i32 @air.load.device_coherent.i32.p1i32(i32 addrspace(1)* %p)
  %old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* %p, i32 %v, i32 4, i32 2, i1 true)
  call void @air.store.device_coherent.i32.p1i32(i32 %old, i32 addrspace(1)* %p)
  ret void
}

define void @tex_coherence_1d_kernel(%struct._texture_2d_t addrspace(1)* %rw2d, %struct._texture_1d_t addrspace(1)* %t1d, %struct._sampler_t addrspace(2)* %smp, i8 addrspace(4)* %ib, i32 addrspace(1)* %in, <4 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %c2 = insertelement <2 x i32> <i32 0, i32 1>, i32 %tid, i32 0
  call void @air.write_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* %rw2d, <2 x i32> %c2, <4 x float> <float 1.0, float 2.0, float 3.0, float 4.0>, i32 0, i32 3)
  %sp = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* %rw2d, %struct._sampler_t addrspace(2)* %smp, <2 x i32> %c2, <2 x i32> zeroinitializer, i32 0, i32 3)
  %spv = extractvalue { <4 x float>, i8 } %sp, 0
  %res = extractvalue { <4 x float>, i8 } %sp, 1
  %r1d = call { <4 x float>, i8 } @air.read_texture_1d.v4f32(%struct._texture_1d_t addrspace(1)* %t1d, %struct._sampler_t addrspace(2)* %smp, i32 %tid, i32 3, i32 0, i32 1)
  %v1d = extractvalue { <4 x float>, i8 } %r1d, 0
  %packed = load i32, i32 addrspace(1)* %in, align 4
  %uh = call <4 x half> @air.unpack.unorm.4x8.v4f16(i32 %packed)
  %uf = fpext <4 x half> %uh to <4 x float>
  %cell = call i8 addrspace(4)* @air.imageblock_data(<2 x i32> <i32 0, i32 0>, i32 0, i32 0)
  call void @air.write_imageblock_slice_to_texture_2d.i16.v4i32(%struct._texture_2d_t addrspace(1)* %rw2d, i8 addrspace(4)* %cell, i1 false, <2 x i16> zeroinitializer, <2 x i16> zeroinitializer, <2 x i16> zeroinitializer, i16 0, i1 false, i32 3)
  %resf = uitofp i8 %res to float
  %sum0 = fadd <4 x float> %spv, %v1d
  %sum1 = fadd <4 x float> %sum0, %uf
  %final = insertelement <4 x float> %sum1, float %resf, i32 3
  store <4 x float> %final, <4 x float> addrspace(1)* %out, align 16
  ret void
}

define <4 x i32> @fs_semantics_parity(<4 x i32> %fb, i32 %layer, i32 %vp, i32 %prim) {
entry:
  %ns = call i32 @air.get_num_samples.i32()
  %s0 = add i32 %layer, %vp
  %s1 = add i32 %s0, %prim
  %s2 = add i32 %s1, %ns
  %v0 = insertelement <4 x i32> %fb, i32 %s2, i32 0
  ret <4 x i32> %v0
}

define void @math_edge_cases_kernel(float addrspace(1)* %in_f, half addrspace(1)* %in_h, float addrspace(1)* %out, i32 %tid) {
entry:
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i32 %tid
  %ph = getelementptr inbounds half, half addrspace(1)* %in_h, i32 %tid
  %x = load float, float addrspace(1)* %pf, align 4
  %h = load half, half addrspace(1)* %ph, align 2
  %rf = call float @air.round.f32(float %x)
  %rh = call half @air.round.f16(half %h)
  %as = call half @air.asin.f16(half %h)
  %ac = call half @air.acos.f16(half %h)
  %pw = call float @air.pow.f32(float %x, float %rf)
  %sum_h0 = fadd half %rh, %as
  %sum_h1 = fadd half %sum_h0, %ac
  %sum_f = fpext half %sum_h1 to float
  %res = fadd float %pw, %sum_f
  %po = getelementptr inbounds float, float addrspace(1)* %out, i32 %tid
  store float %res, float addrspace(1)* %po, align 4
  ret void
}

define void @quad_and_int_ops_kernel(i32 addrspace(1)* %in_i, float addrspace(1)* %in_f, half addrspace(1)* %in_h, float addrspace(1)* %out, i32 %tid) {
entry:
  %pi = getelementptr inbounds i32, i32 addrspace(1)* %in_i, i32 %tid
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i32 %tid
  %ph = getelementptr inbounds half, half addrspace(1)* %in_h, i32 %tid
  %iv = load i32, i32 addrspace(1)* %pi, align 4
  %fv = load float, float addrspace(1)* %pf, align 4
  %hv = load half, half addrspace(1)* %ph, align 2
  %qu = call i32 @air.quad_shuffle_up.i32(i32 %iv, i16 1)
  %qd = call i32 @air.quad_shuffle_down.i32(i32 %qu, i16 2)
  %cond = icmp ne i32 %qd, 0
  %qb = call i64 @air.quad_ballot(i1 %cond)
  %qa = call i1 @air.quad_any(i1 %cond)
  %ql = call i1 @air.quad_all(i1 %cond)
  %qf = call i1 @air.quad_is_first()
  %qbf = call i32 @air.quad_broadcast_first.i32(i32 %qd)
  %qis = call i32 @air.quad_prefix_inclusive_sum.i32(i32 %qbf)
  %qep = call float @air.quad_prefix_exclusive_product.f32(float %fv)
  %ms32 = call i32 @air.mad_sat.s.i32(i32 %qis, i32 %iv, i32 %tid)
  %iv16 = trunc i32 %iv to i16
  %ms16 = call i16 @air.mad_sat.u.i16(i16 %iv16, i16 3, i16 5)
  %mh32 = call i32 @air.mad_hi.s.i32(i32 %ms32, i32 %iv, i32 %tid)
  %mh16 = call i16 @air.mad_hi.u.i16(i16 %ms16, i16 %iv16, i16 1)
  %ha = call i32 @air.hadd.s.i32(i32 %mh32, i32 %iv)
  %rha = call i32 @air.rhadd.u.i32(i32 %ha, i32 %tid)
  %eb16 = call i16 @air.extract_bits.s.i16(i16 %mh16, i32 %tid, i32 8)
  %eb32 = call i32 @air.extract_bits.u.i32(i32 %rha, i32 %tid, i32 16)
  %ib16 = call i16 @air.insert_bits.i16(i16 %eb16, i16 %iv16, i32 4, i32 8)
  %iv8 = trunc i32 %iv to i8
  %ib8 = call i8 @air.insert_bits.i8(i8 %iv8, i8 5, i32 2, i32 4)
  %fr32 = call float @air.fract.f32(float %fv)
  %fr16 = call half @air.fract.f16(half %hv)
  %th16 = call half @air.tanh.f16(half %hv)
  %sh16 = call half @air.sinh.f16(half %hv)
  %ash16 = call half @air.asinh.f16(half %hv)
  %ath16 = call half @air.atanh.f16(half %hv)
  %h0 = fadd half %fr16, %th16
  %h1 = fadd half %sh16, %ash16
  %h2 = fadd half %h0, %h1
  %h3 = fadd half %h2, %ath16
  %hf = fpext half %h3 to float
  %qb32 = trunc i64 %qb to i32
  %fl0 = select i1 %qa, i32 1, i32 0
  %fl1 = select i1 %ql, i32 2, i32 0
  %fl2 = select i1 %qf, i32 4, i32 0
  %ib16e = sext i16 %ib16 to i32
  %ib8e = zext i8 %ib8 to i32
  %isum0 = add i32 %eb32, %qb32
  %isum1 = add i32 %isum0, %fl0
  %isum2 = add i32 %isum1, %fl1
  %isum3 = add i32 %isum2, %fl2
  %isum4 = add i32 %isum3, %ib16e
  %isum5 = add i32 %isum4, %ib8e
  %iflt = sitofp i32 %isum5 to float
  %fsum0 = fadd float %qep, %fr32
  %fsum1 = fadd float %fsum0, %hf
  %fsum2 = fadd float %fsum1, %iflt
  %po = getelementptr inbounds float, float addrspace(1)* %out, i32 %tid
  store float %fsum2, float addrspace(1)* %po, align 4
  ret void
}

define void @is_uniform_assume_only_kernel(i32 addrspace(1)* %in, i32 addrspace(1)* %out, i32 %tid) {
entry:
  %v = load i32, i32 addrspace(1)* %in, align 4
  %u = call i1 @air.is_uniform.i32(i32 %v)
  call void @llvm.assume(i1 %u)
  %r = add i32 %v, %tid
  %po = getelementptr inbounds i32, i32 addrspace(1)* %out, i32 %tid
  store i32 %r, i32 addrspace(1)* %po, align 4
  ret void
}

define <4 x i16> @fs_sample_pos_and_signed_short(i32 %sid) {
entry:
  %sp = call <2 x float> @air.get_sample_position.v2f32(i32 %sid)
  %x = extractelement <2 x float> %sp, i32 0
  %y = extractelement <2 x float> %sp, i32 1
  %xi = fptosi float %x to i16
  %yi = fptosi float %y to i16
  %r0 = insertelement <4 x i16> <i16 -1, i16 -2, i16 -3, i16 -4>, i16 %xi, i32 0
  %r1 = insertelement <4 x i16> %r0, i16 %yi, i32 1
  ret <4 x i16> %r1
}

; General bfloat16 math/subgroup promotion + exact period-1 pole-safe tanpi
define void @bf16_extended_math_kernel(bfloat addrspace(1)* %in_a, bfloat addrspace(1)* %in_b, float addrspace(1)* %in_f, bfloat addrspace(1)* %out_bf, float addrspace(1)* %out_f, i32 %tid) {
entry:
  %idx = zext i32 %tid to i64
  %pa = getelementptr inbounds bfloat, bfloat addrspace(1)* %in_a, i64 %idx
  %pb = getelementptr inbounds bfloat, bfloat addrspace(1)* %in_b, i64 %idx
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i64 %idx
  %a = load bfloat, bfloat addrspace(1)* %pa, align 2
  %b = load bfloat, bfloat addrspace(1)* %pb, align 2
  %f = load float, float addrspace(1)* %pf, align 4
  %m0 = call bfloat @air.fmod.bf16(bfloat %a, bfloat %b)
  %m1 = call bfloat @air.exp2.bf16(bfloat %m0)
  %m2 = call bfloat @air.tanh.bf16(bfloat %m1)
  %m3 = call bfloat @air.round.bf16(bfloat %m2)
  %m4 = call bfloat @air.sqrt.bf16(bfloat %m3)
  %m5 = call bfloat @air.fract.bf16(bfloat %m4)
  %m6 = call bfloat @air.tanpi.bf16(bfloat %m5)
  %m7 = call bfloat @air.copysign.bf16(bfloat %m6, bfloat %b)
  %m8 = call bfloat @air.ldexp.bf16(bfloat %m7, i32 3)
  %m9 = call bfloat @air.fdim.bf16(bfloat %m8, bfloat %a)
  %m10 = call bfloat @air.asin.bf16(bfloat %m9)
  %m11 = call bfloat @air.simd_sum.bf16(bfloat %m10)
  %tf = call float @air.tanpi.f32(float %f)
  %pob = getelementptr inbounds bfloat, bfloat addrspace(1)* %out_bf, i64 %idx
  %pof = getelementptr inbounds float, float addrspace(1)* %out_f, i64 %idx
  store bfloat %m11, bfloat addrspace(1)* %pob, align 2
  store float %tf, float addrspace(1)* %pof, align 4
  ret void
}

; Void vertex shader writing only a device buffer (rasterizationEnabled = NO, no [[position]])
define void @void_buf_write_vs(float addrspace(1)* %out, i32 %vid) {
entry:
  %idx = zext i32 %vid to i64
  %p = getelementptr inbounds float, float addrspace(1)* %out, i64 %idx
  %fv = uitofp i32 %vid to float
  store float %fv, float addrspace(1)* %p, align 4
  ret void
}

; Void vertex shader without memory writes or [[position]] (guards NGG culling off)
define void @void_noop_vs(i32 %vid) {
entry:
  ret void
}

; Quad shuffle_and_fill + subgroup/quad thread-index queries + min3/max3 + addsat/subsat
define void @quad_fill_and_int_intrinsics_kernel(i32 addrspace(1)* %in_i, float addrspace(1)* %in_f, <3 x half> addrspace(1)* %in_h3, i32 addrspace(1)* %out_i, float addrspace(1)* %out_f, i32 %tid) {
entry:
  %pi = getelementptr inbounds i32, i32 addrspace(1)* %in_i, i32 %tid
  %pf = getelementptr inbounds float, float addrspace(1)* %in_f, i32 %tid
  %ph = getelementptr inbounds <3 x half>, <3 x half> addrspace(1)* %in_h3, i32 %tid
  %iv = load i32, i32 addrspace(1)* %pi, align 4
  %fv = load float, float addrspace(1)* %pf, align 4
  %hv = load <3 x half>, <3 x half> addrspace(1)* %ph, align 8
  %qf_h3 = call <3 x half> @air.quad_shuffle_and_fill_down.v3f16(<3 x half> %hv, <3 x half> zeroinitializer, i16 1)
  %qf_f = call float @air.quad_shuffle_and_fill_up.f32(float %fv, float 1.0, i16 2, i16 4)
  %qf_f0 = call float @air.quad_shuffle_and_fill_up.f32(float %qf_f, float 2.0, i16 0, i16 4)
  %qf_f4 = call float @air.quad_shuffle_and_fill_up.f32(float %qf_f0, float 3.0, i16 4, i16 4)
  %b8 = trunc i32 %iv to i8
  %qf_u8 = call i8 @air.quad_shuffle_and_fill_down.u.i8(i8 %b8, i8 7, i16 1, i16 2)
  %s0 = call i32 @air.get_thread_index_in_simdgroup.i32()
  %s1 = call i32 @air.get_simdgroup_index_in_threadgroup.i32()
  %s2 = call i32 @air.get_simdgroups_per_threadgroup.i32()
  %s3 = call i32 @air.get_quadgroup_size.i32()
  %s4 = call i32 @air.get_thread_index_in_quadgroup.i32()
  %s5 = call i32 @air.get_quadgroup_index_in_threadgroup.i32()
  %s6 = call i32 @air.get_quadgroups_per_threadgroup.i32()
  %mn_s = call i32 @air.min3.s.i32(i32 %iv, i32 %s0, i32 %s1)
  %mn_u = call i32 @air.min3.u.i32(i32 %mn_s, i32 %s2, i32 %s3)
  %mx_s = call i32 @air.max3.s.i32(i32 %mn_u, i32 %s4, i32 %s5)
  %mx_u = call i32 @air.max3.u.i32(i32 %mx_s, i32 %s6, i32 %tid)
  %as_u = call i32 @air.addsat.u.i32(i32 %mx_u, i32 %iv)
  %as_s = call i32 @air.addsat.s.i32(i32 %as_u, i32 -3)
  %ss_u = call i32 @air.subsat.u.i32(i32 %as_s, i32 1)
  %ss_s = call i32 @air.subsat.s.i32(i32 %ss_u, i32 %tid)
  %u8e = zext i8 %qf_u8 to i32
  %iout = add i32 %ss_s, %u8e
  %h0 = extractelement <3 x half> %qf_h3, i32 0
  %h0f = fpext half %h0 to float
  %fout = fadd float %qf_f4, %h0f
  %poi = getelementptr inbounds i32, i32 addrspace(1)* %out_i, i32 %tid
  %pof = getelementptr inbounds float, float addrspace(1)* %out_f, i32 %tid
  store i32 %iout, i32 addrspace(1)* %poi, align 4
  store float %fout, float addrspace(1)* %pof, align 4
  ret void
}

; air.block_read_texture_2d + 2d_array (with non-null and null out_nack_ptr)
define void @block_read_texture_2d_kernel(%struct._texture_2d_t addrspace(1)* %t2d, %struct._texture_2d_array_t addrspace(1)* %t2da, %struct._sampler_t addrspace(2)* %smp, <4 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %colors = alloca [4 x <4 x float>], align 16
  %nacks = alloca [4 x i8], align 1
  %cptr = getelementptr inbounds [4 x <4 x float>], [4 x <4 x float>]* %colors, i32 0, i32 0
  %nptr = getelementptr inbounds [4 x i8], [4 x i8]* %nacks, i32 0, i32 0
  %c0 = insertelement <2 x i32> undef, i32 %tid, i32 0
  %coord = insertelement <2 x i32> %c0, i32 1, i32 1
  call void @air.block_read_texture_2d.v4f32(%struct._texture_2d_t addrspace(1)* %t2d, %struct._sampler_t addrspace(2)* %smp, <2 x i32> %coord, <2 x i32> zeroinitializer, i32 0, i32 0, <4 x float>* %cptr, i8* %nptr, <2 x i32> <i32 2, i32 2>)
  %v0 = load <4 x float>, <4 x float>* %cptr, align 16
  %p3 = getelementptr inbounds <4 x float>, <4 x float>* %cptr, i32 3
  %v3 = load <4 x float>, <4 x float>* %p3, align 16
  %nk = load i8, i8* %nptr, align 1
  %nkf = uitofp i8 %nk to float
  call void @air.block_read_texture_2d_array.v4f32(%struct._texture_2d_array_t addrspace(1)* %t2da, %struct._sampler_t addrspace(2)* %smp, <2 x i32> %coord, i32 0, <2 x i32> zeroinitializer, i32 0, i32 0, <4 x float>* %cptr, i8* null, <2 x i32> <i32 2, i32 1>)
  %va = load <4 x float>, <4 x float>* %cptr, align 16
  %s0 = fadd <4 x float> %v0, %v3
  %s1 = fadd <4 x float> %s0, %va
  %x0 = extractelement <4 x float> %s1, i32 0
  %x1 = fadd float %x0, %nkf
  %fin = insertelement <4 x float> %s1, float %x1, i32 0
  %po = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i32 %tid
  store <4 x float> %fin, <4 x float> addrspace(1)* %po, align 16
  ret void
}

; Imageblock 8-byte aligned stride + _imageblock_base wrapper + OOB guard + 2d_array i8 slice + dynamic has_size + selected texture
define void @imageblock_wrapper_array_oob_kernel(%struct._texture_2d_array_t addrspace(1)* %ta0, %struct._texture_2d_array_t addrspace(1)* %ta1, %"struct.metal::_imageblock_base" %ibw, i32 addrspace(1)* %out, i32 %tid) {
entry:
  %ibp = extractvalue %"struct.metal::_imageblock_base" %ibw, 0
  %c0 = insertelement <2 x i32> undef, i32 %tid, i32 0
  %coord = insertelement <2 x i32> %c0, i32 0, i32 1
  %cell = call i8 addrspace(4)* @air.imageblock_data(<2 x i32> %coord, i32 0, i32 0)
  %cell32 = bitcast i8 addrspace(4)* %cell to i32 addrspace(4)*
  store i32 %tid, i32 addrspace(4)* %cell32, align 4
  %rd = load i32, i32 addrspace(4)* %cell32, align 4
  %po = getelementptr inbounds i32, i32 addrspace(1)* %out, i32 %tid
  store i32 %rd, i32 addrspace(1)* %po, align 4
  %pick = icmp eq i32 %tid, 0
  %tsel = select i1 %pick, %struct._texture_2d_array_t addrspace(1)* %ta0, %struct._texture_2d_array_t addrspace(1)* %ta1
  call void @air.write_imageblock_slice_to_texture_2d_array.i16.v4i8(%struct._texture_2d_array_t addrspace(1)* %tsel, i8 addrspace(4)* %ibp, i1 %pick, <2 x i16> zeroinitializer, <2 x i16> <i16 2, i16 2>, <2 x i16> zeroinitializer, i32 1, i16 0, i1 false, i32 3)
  ret void
}

; Non-NIR-width LLVM vector (<10 x float>) load, extract, insert, shuffle, store
define void @non_nir_wide_vec10_kernel(<10 x float> addrspace(1)* %in, <10 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %pi = getelementptr inbounds <10 x float>, <10 x float> addrspace(1)* %in, i32 %tid
  %v = load <10 x float>, <10 x float> addrspace(1)* %pi, align 4
  %e0 = extractelement <10 x float> %v, i32 0
  %e9 = extractelement <10 x float> %v, i32 9
  %sum = fadd float %e0, %e9
  %v2 = insertelement <10 x float> %v, float %sum, i32 5
  %shuf = shufflevector <10 x float> %v2, <10 x float> %v, <10 x i32> <i32 9, i32 8, i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  %po = getelementptr inbounds <10 x float>, <10 x float> addrspace(1)* %out, i32 %tid
  store <10 x float> %shuf, <10 x float> addrspace(1)* %po, align 4
  ret void
}

; Overclaimed align 16 on 20-byte-strided threadgroup float4 must clamp to 4B (no b64/b128).
define void @shared_align_clamp_kernel(<4 x float> addrspace(3)* %smem, <4 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %raw = bitcast <4 x float> addrspace(3)* %smem to i8 addrspace(3)*
  %off = mul i32 %tid, 20
  %p8 = getelementptr inbounds i8, i8 addrspace(3)* %raw, i32 %off
  %p = bitcast i8 addrspace(3)* %p8 to <4 x float> addrspace(3)*
  %v = load <4 x float>, <4 x float> addrspace(3)* %p, align 16
  %w = fadd <4 x float> %v, <float 1.0, float 2.0, float 3.0, float 4.0>
  store <4 x float> %w, <4 x float> addrspace(3)* %p, align 16
  %po = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i32 %tid
  store <4 x float> %w, <4 x float> addrspace(1)* %po, align 16
  ret void
}

; Proven 16B-aligned threadgroup float4 keeps align 16 and emits ds_read_b128/ds_write_b128.
define void @shared_align_keep_b128_kernel(<4 x float> addrspace(3)* %smem, <4 x float> addrspace(1)* %out, i32 %tid) {
entry:
  %p = getelementptr inbounds <4 x float>, <4 x float> addrspace(3)* %smem, i32 %tid
  %v = load <4 x float>, <4 x float> addrspace(3)* %p, align 16
  %w = fadd <4 x float> %v, <float 1.0, float 2.0, float 3.0, float 4.0>
  store <4 x float> %w, <4 x float> addrspace(3)* %p, align 16
  %po = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %out, i32 %tid
  store <4 x float> %w, <4 x float> addrspace(1)* %po, align 16
  ret void
}

; Device buffers mutated only via atomic RMW / cmpxchg must promote reflected access to WRITE
; even when AIR parameter metadata reports only "air.read".
define void @atomic_ro_meta_write_promote_kernel(i32 addrspace(1)* %rmw_buf, i32 addrspace(1)* %cas_buf, i32 %tid) {
entry:
  %p0 = getelementptr inbounds i32, i32 addrspace(1)* %rmw_buf, i32 %tid
  %old0 = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* %p0, i32 1, i32 4, i32 2, i1 true)
  %p1 = getelementptr inbounds i32, i32 addrspace(1)* %cas_buf, i32 %tid
  %exp = alloca i32, align 4
  store i32 %old0, i32* %exp, align 4
  %old1 = call i32 @air.atomic.global.cmpxchg.weak.i32(i32 addrspace(1)* %p1, i32* %exp, i32 7, i32 0, i32 0, i32 2, i1 true)
  ret void
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.kernel = !{!10, !40, !50, !60, !70, !90, !100, !110, !130, !160, !170, !180, !190, !200, !210, !220}
!air.fragment = !{!20, !30, !80, !120}
!air.vertex = !{!140, !150}

!0 = !{i32 2, i32 7, i32 0}
!1 = !{!"Metal", i32 3, i32 2, i32 0}
!2 = !{}
!3 = !{!4}
!4 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}

!10 = !{ptr @argbuf_write_kernel, !2, !11}
!11 = !{!12, !15, !16}
!12 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !13, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Args", !"air.arg_name", !"args"}
!13 = !{i32 0, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !14}
!14 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!15 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"ulong", !"air.arg_name", !"src"}
!16 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}

!20 = !{ptr @null_buffer_fs, !3, !21}
!21 = !{!22}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}

!30 = !{ptr @lod_query_fs, !3, !31}
!31 = !{!32, !33, !34}
!32 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!33 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!34 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}

!40 = !{ptr @mips_1d_kernel, !2, !41}
!41 = !{!42, !43}
!42 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture1d<float, sample>", !"air.arg_name", !"t"}
!43 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}

!50 = !{ptr @cube_read_kernel, !2, !51}
!51 = !{!52, !53}
!52 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube_array<float, sample>", !"air.arg_name", !"t"}
!53 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}

!60 = !{ptr @coh_atomic_kernel, !2, !61}
!61 = !{!62, !63}
!62 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"buf"}
!63 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

!70 = !{ptr @tex_coherence_1d_kernel, !2, !71}
!71 = !{!72, !73, !74, !75, !76, !77, !78}
!72 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"rw2d"}
!73 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texture1d<float, read>", !"air.arg_name", !"t1d"}
!74 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"smp"}
!75 = !{i32 3, !"air.imageblock", !"air.imageblock_data_size", i32 16, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<uint4, layout_explicit>", !"air.arg_name", !"ib"}
!76 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!77 = !{i32 5, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!78 = !{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}

!80 = !{ptr @fs_semantics_parity, !81, !82}
!81 = !{!87}
!82 = !{!83, !84, !85, !86}
!83 = !{i32 0, !"air.render_target", i32 0, !"air.arg_type_name", !"int4", !"air.arg_name", !"fb"}
!84 = !{i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!85 = !{i32 2, !"air.viewport_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"vp"}
!86 = !{i32 3, !"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"prim"}
!87 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"int4"}
!90 = !{ptr @math_edge_cases_kernel, !2, !91}
!91 = !{!92, !93, !94, !95}
!92 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!93 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"in_h"}
!94 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!95 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!100 = !{ptr @quad_and_int_ops_kernel, !2, !101}
!101 = !{!102, !103, !104, !105, !106}
!102 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"in_i"}
!103 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!104 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half", !"air.arg_name", !"in_h"}
!105 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!106 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!110 = !{ptr @is_uniform_assume_only_kernel, !2, !111}
!111 = !{!112, !113, !114}
!112 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!113 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!114 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!120 = !{ptr @fs_sample_pos_and_signed_short, !121, !122}
!121 = !{!123}
!122 = !{!124}
!123 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"short4"}
!124 = !{i32 0, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sid"}
!130 = !{ptr @bf16_extended_math_kernel, !2, !131}
!131 = !{!132, !133, !134, !135, !136, !137}
!132 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"in_a"}
!133 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"in_b"}
!134 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!135 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"out_bf"}
!136 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out_f"}
!137 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!140 = !{ptr @void_buf_write_vs, !2, !141}
!141 = !{!142, !143}
!142 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!143 = !{i32 1, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!150 = !{ptr @void_noop_vs, !2, !151}
!151 = !{!152}
!152 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!160 = !{ptr @quad_fill_and_int_intrinsics_kernel, !2, !161}
!161 = !{!162, !163, !164, !165, !166, !167}
!162 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"in_i"}
!163 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in_f"}
!164 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"half3", !"air.arg_name", !"in_h3"}
!165 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"out_i"}
!166 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out_f"}
!167 = !{i32 5, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!170 = !{ptr @block_read_texture_2d_kernel, !2, !171}
!171 = !{!172, !173, !174, !175, !176}
!172 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t2d"}
!173 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<float, read>", !"air.arg_name", !"t2da"}
!174 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"smp"}
!175 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!176 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!180 = !{ptr @imageblock_wrapper_array_oob_kernel, !2, !181}
!181 = !{!182, !183, !184, !185, !186}
!182 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<char, write>", !"air.arg_name", !"ta0"}
!183 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<uchar, write>", !"air.arg_name", !"ta1"}
!184 = !{i32 2, !"air.imageblock", !"air.imageblock_data_size", i32 2, !"air.address_space", i32 4, !"air.arg_type_name", !"imageblock<uchar4, layout_explicit>", !"air.arg_name", !"ibw"}
!185 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!186 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!190 = !{ptr @non_nir_wide_vec10_kernel, !2, !191}
!191 = !{!192, !193, !194}
!192 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!193 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!194 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!200 = !{ptr @shared_align_clamp_kernel, !2, !201}
!201 = !{!202, !203, !204}
!202 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"smem"}
!203 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!204 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!210 = !{ptr @shared_align_keep_b128_kernel, !2, !211}
!211 = !{!212, !213, !214}
!212 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"smem"}
!213 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!214 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!220 = !{ptr @atomic_ro_meta_write_promote_kernel, !2, !221}
!221 = !{!222, !223, !224}
!222 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"rmw_buf"}
!223 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"cas_buf"}
!224 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
