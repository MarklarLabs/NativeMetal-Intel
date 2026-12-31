# Contributing to NativeMetal (`air/`)

Thank you for helping improve the shared backend-neutral Apple `MTLB` / LLVM bitcode / `AIR -> Mesa NIR` frontend.

## Repository Scope & Upstream Preservation

- Active work in this repository lives strictly under `air/` (`air/compiler/`, `air/tests/`, `air/tools/`).
- Upstream [`UniXNU/NativeMetal`](https://github.com/UniXNU/NativeMetal) directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`, `tools/`, `.github/workflows/pr-checks.yml`, `.github/scripts/pr_guard.py`) must remain unmodified unless explicitly syncing upstream commits.
- Downstream vendor compiler backends consume `air/` via `git merge`:
  - [`MarklarLabs/NativeMetal-AMD`](https://github.com/MarklarLabs/NativeMetal-AMD) (`amd/`, Mesa 27 ACO)
  - [`MarklarLabs/NativeMetal-Intel`](https://github.com/MarklarLabs/NativeMetal-Intel) (`intel/`, Mesa 27 `brw` + `jay`)

## Architectural & Licensing Boundaries

1. **Zero `libLLVM`, Zero SPIR-V**: Never link or include `libLLVM`, `libvtn`, `spirv_to_nir`, or SPIR-V headers anywhere under `air/`.
2. **Backend Neutrality**: `air/compiler/` must never include vendor compiler headers (`aco_*`, `brw_*`, `jay_*`) or Linux DRM headers. Parameterize vendor differences through `NmAirCompilerOptions`, `NmAirMatrixTargetPolicy`, and backend-neutral call attributes.
3. **Clean-Room & License Firewall**:
   - Preserve `BSD-2-Clause-Patent` licensing and per-file SPDX headers (`// SPDX-License-Identifier: BSD-2-Clause-Patent`) across `air/`.
   - Never paste decompiler pseudocode, unpublished Apple private headers, or code from incompatible licenses (`GPL-3.0`, `APSL-2.0`, `MITNC`, or unlicensed repositories).
4. **Modularity & Feature Preservation**:
   - Keep every `.cpp` unit under `air/compiler/` focused on a single subsystem responsibility and at or below **3,500 lines**.
   - Never silently disable existing lowering paths, fail-closed bounds checks, or DoS ceilings; add a focused regression test for every non-trivial fix.

## Local Verification Before Opening a PR

Run both the hygiene gate and the ASan + UBSan test/fuzzer suite before committing:

```bash
bash air/tools/check-hygiene.sh
make -C air/tests -j"$(nproc)" CXX=clang++ all
```

On NixOS, wrap offline runs in `nix-shell -p clang gnumake llvm python3`.

## Public Repository & Commit Hygiene

- Keep private home paths, usernames, RFC 1918 IP addresses, and hardcoded Homebrew prefixes out of tracked files and commit messages.
- Use clear, conventional commit subjects (`feat(air): ...`, `fix(air): ...`, `perf(air): ...`, `docs: ...`).
