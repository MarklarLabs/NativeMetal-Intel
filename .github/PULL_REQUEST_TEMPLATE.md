## Summary

<!-- Describe what changed in `air/` and why. Reference related issues with `Fixes #...` or `Refs #...`. -->

## Verification Checklist

### Offline Frontend Gates
- [ ] `bash air/tools/check-hygiene.sh` passes (zero private paths/IPs/Homebrew prefixes, zero `libLLVM`/SPIR-V/backend headers, zero legacy vendor prefixes, `<= 3500` lines per `.cpp`)
- [ ] `make -C air/tests CXX=clang++ all` passes under ASan + UBSan (`test_air_parser` and 25,000-iteration `fuzz_bitcode_reader_standalone`)
- [ ] Added or extended a focused regression test in `air/tests/` for every non-trivial parser, metadata, or lowering fix

### Upstream & Architectural Boundaries
- [ ] Upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, `.github/scripts/pr_guard.py`) remain untouched unless explicitly syncing upstream
- [ ] `air/compiler/` introduces zero `libLLVM`, `libvtn`, `spirv_to_nir`, SPIR-V, Linux DRM, or vendor backend (`aco_*`, `brw_*`, `jay_*`) header dependencies
- [ ] Per-file `BSD-2-Clause-Patent` SPDX headers and clean-room boundaries are preserved (no decompiler output, private headers, or incompatible-license code)
- [ ] Downstream compatibility impact on `MarklarLabs/NativeMetal-AMD` and `MarklarLabs/NativeMetal-Intel` noted if `NmAirCompilerOptions` / `NmAirLoweringOptions` / `NmAirReflectionMeta` changed

### Public Repository Hygiene
- [ ] Zero private host paths, usernames, RFC 1918 IPs, or hardcoded Homebrew prefixes in tracked files or commit messages
