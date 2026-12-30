# NativeMetal — Backend-Neutral Apple AIR-to-NIR Frontend

`NativeMetal` provides an OS-agnostic, zero-`libLLVM`, zero-SPIR-V Apple Metal Library (`MTLB`), LLVM/AIR bitcode, and `AIR -> Mesa NIR` compiler frontend under [`air/`](air/), forked from [`UniXNU/NativeMetal`](https://github.com/UniXNU/NativeMetal) under `BSD-2-Clause-Patent`.

## Repository Topology

- **`NativeMetal` (`air/`)**: Shared backend-neutral `MTLB + Bitcode + AIR -> NIR` frontend (`air/compiler/`, `air/tests/`, `air/tools/`). Upstream `UniXNU/NativeMetal` directories (`cpp/`, `objc/`, `rust/`, `schema/`, `manifests/`, `linux-busybox/`) remain untouched for clean upstream merges.
- **`MarklarLabs/NativeMetal-Intel` (`intel/`)**: Standalone downstream Intel compiler (`libnativemetal_intel.so`) consuming `air/` via `git merge` and compiling directly to Intel EU / Xe ISA via Mesa 27 `jay` (`Xe2`/`Xe3`) and `brw` (`GFX9`–`GFX125`, `XE3P`).
- **`MarklarLabs/NativeMetal-AMD` (`amd/`)**: Standalone downstream AMD compiler (`libnativemetal_amd.so`) consuming `air/` via `git merge` and compiling directly to AMD RDNA4 (`GFX12`) ISA via Mesa 27 `ACO`.

## Verification

```bash
make -C air/tests all
bash air/tools/check-hygiene.sh
```
