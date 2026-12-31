# NativeMetal Engineering Guidelines

## Scope & Upstream Preservation
- Active frontend development lives strictly under `air/` (`air/compiler/`, `air/tests/`, `air/tools/`).
- Upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, `.github/scripts/pr_guard.py`) and `BSD-2-Clause-Patent` license notices must remain untouched unless explicitly syncing upstream.
- **GitHub write boundary**: Never push, open PRs, tag, or comment on issues without explicit user permission.

## Architectural & Quality Guardrails
1. **Zero `libLLVM`, Zero SPIR-V**: Never link or include `libLLVM`, `libvtn`, `spirv_to_nir`, or SPIR-V headers in `air/`.
2. **Backend Neutrality**: `air/compiler/` must never include vendor backend compiler headers (`aco_*`, `brw_*`, `jay_*`) or Linux DRM headers. Parameterize vendor differences through `NmAirCompilerOptions` (`NmAirMatrixTargetPolicy`, `partial_tg_force_1d_tiles`, and backend-neutral ray-tracing call attributes).
3. **Feature Preservation & Fail-Closed Boundaries**: Never silently disable lowering paths, bounds checks, or DoS budgets, and never add fake-success stubs. Keep every `air/compiler/*.cpp` unit at or below 3,500 lines along real subsystem seams.
4. **Public Repository Hygiene**: Never put private home paths, usernames, RFC 1918 IP addresses, or hardcoded Homebrew prefixes in tracked files or commit messages.
5. **Verification Gate**: Every change must pass `make -C air/tests CXX=clang++ all` (ASan + UBSan `test_air_parser` and standalone bitcode fuzzer) and `bash air/tools/check-hygiene.sh`.
