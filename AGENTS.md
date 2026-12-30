# NativeMetal Engineering Guidelines

## Scope & Upstream Preservation
- Active frontend development lives strictly under `air/` (`air/compiler/`, `air/tests/`, `air/tools/`).
- Upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`) and `BSD-2-Clause-Patent` license notices must remain untouched.

## Architectural Guardrails
1. **Zero `libLLVM`, Zero SPIR-V**: Never link or include `libLLVM`, `libvtn`, `spirv_to_nir`, or SPIR-V headers in `air/`.
2. **Backend Neutrality**: `air/compiler/` must never include vendor backend compiler headers (`aco_*`, `brw_*`, `jay_*`) or Linux DRM headers. Parameterize vendor differences through `NmAirCompilerOptions` (`NmAirMatrixTargetPolicy` and backend-neutral ray-tracing call attributes).
3. **Verification Gate**: Every change must pass `make -C air/tests all` (ASan + UBSan `test_air_parser` and standalone bitcode fuzzer) and `bash air/tools/check-hygiene.sh`.
