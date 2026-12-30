#!/usr/bin/env bash
# Build standalone Mesa 27 zero-SPIR-V / zero-libvtn / zero-libmda static Intel
# compiler & device libraries (libnir, libintel_compiler_nir, libintel_compiler_gen,
# libintel_compiler [brw], libintel_compiler_jay [jay], libintel_dev, libisl,
# libcompiler, libmesa_util*, libblake3) in Release and/or Debug configurations,
# and auto-generate garnet_mesa_abi_flags.h from compile_commands.json.
#
# Usage:
#   build-nir-intel.sh [MESA_SRC] OUT_DIR [--mode release|debug|both]
#
# Env vars:
#   NM_INTEL_MESA_SRC         Fallback Mesa source path if only OUT_DIR is given.
#   NM_INTEL_MESA_BUILD_MODE  Default build mode (both|release|debug). Default: both.
#   NM_INTEL_OPT_BASELINE=1   Omit -march=x86-64-v3 on x86_64 release builds.
#   MESON / NINJA             Optional meson / ninja binary overrides.
set -euo pipefail

MESON_BIN="${MESON:-meson}"
NINJA_BIN="${NINJA:-ninja}"

usage() {
    echo "usage: build-nir-intel.sh [MESA_SRC] OUT_DIR [--mode release|debug|both]" >&2
    exit 1
}

MODE="${NM_INTEL_MESA_BUILD_MODE:-both}"
POSITIONAL=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --mode)
            [ "$#" -ge 2 ] || usage
            MODE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

case "${#POSITIONAL[@]}" in
    1)
        SRC="${NM_INTEL_MESA_SRC:?set NM_INTEL_MESA_SRC or pass MESA_SRC}"
        OUT="${POSITIONAL[0]}"
        ;;
    2)
        SRC="${POSITIONAL[0]}"
        OUT="${POSITIONAL[1]}"
        ;;
    *)
        usage
        ;;
esac

case "$MODE" in
    release) MODES=(release) ;;
    debug)   MODES=(debug) ;;
    both)    MODES=(release debug) ;;
    *)
        echo "error: invalid --mode '$MODE' (expected release, debug, or both)" >&2
        exit 1
        ;;
esac

SRC=$(cd "$SRC" && pwd -P)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)

MESA_COMMIT=$(git -C "$SRC" rev-parse --short=12 HEAD 2>/dev/null || echo "unknown")
UNAME_M=$(uname -m)

STAGED="$OUT/.mesa-src-stripped"
echo "=== Staging stripped Mesa source tree in $STAGED ==="
rm -rf "$STAGED"
mkdir -p "$STAGED"

python3 - "$SRC" "$STAGED" <<'PY'
import os
import re
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

# Directories that need edited meson.build files (created as real dirs, children symlinked).
patch_files = {
    Path("meson.build"),
    Path("src/intel/meson.build"),
    Path("src/intel/compiler/meson.build"),
    Path("src/intel/compiler/brw/meson.build"),
    Path("src/intel/compiler/jay/meson.build"),
}
patch_dirs = set()
for p in patch_files:
    cur = p.parent
    while str(cur) != ".":
        patch_dirs.add(cur)
        cur = cur.parent

def link_tree(cur_src: Path, cur_dst: Path, rel: Path):
    cur_dst.mkdir(parents=True, exist_ok=True)
    for entry in os.scandir(cur_src):
        if entry.name == ".git":
            continue
        child_rel = rel / entry.name
        child_src = Path(entry.path)
        child_dst = cur_dst / entry.name
        if child_rel in patch_files:
            text = child_src.read_text()
            if child_rel == Path("meson.build"):
                # Disable Vulkan BVH GLSL->SPIR-V and OpenCL/CLC LLVM checks for zero-SPIR-V/zero-LLVM standalone compiler builds.
                text = text.replace(
                    "with_bvh = with_amd_vk or with_intel_vk or with_swrast_vk or with_freedreno_vk",
                    "with_bvh = false",
                )
                text = text.replace(
                    "with_gallium_iris, with_gallium_crocus, with_intel_vk, with_intel_hasvk,",
                    "with_gallium_iris, with_gallium_crocus, with_intel_hasvk,",
                )
                print(f"Disabled with_bvh and Intel CLC requirement in {child_rel}")
            elif child_rel == Path("src/intel/meson.build"):
                # Only enter genxml, dev, isl, common, compiler (skip mda, blorp, shaders, ds, perf, vulkan).
                for sub in ("mda", "blorp", "shaders", "perf", "ds", "vulkan", "vulkan_hasvk", "nullhw-layer"):
                    text = re.sub(rf"^(\s*)subdir\('{sub}'\)", rf"\1# stripped: subdir('{sub}')", text, flags=re.M)
                print(f"Stripped non-compiler subdirs in {child_rel}")
            else:
                # Remove idep_vtn and idep_mda dependency tokens cleanly.
                text = re.sub(r'\bidep_vtn\b\s*,\s*', '', text)
                text = re.sub(r',\s*\bidep_vtn\b', '', text)
                text = re.sub(r'\bidep_vtn\b', '', text)
                text = re.sub(r'\bidep_mda\b\s*,\s*', '', text)
                text = re.sub(r',\s*\bidep_mda\b', '', text)
                text = re.sub(r'\bidep_mda\b', '', text)
                print(f"Stripped idep_vtn/idep_mda in {child_rel}")
            child_dst.write_text(text)
        elif child_rel in patch_dirs:
            link_tree(child_src, child_dst, child_rel)
        else:
            os.symlink(child_src, child_dst)

link_tree(src, dst, Path("."))
PY

BASE_TARGETS=(
    src/compiler/nir/libnir.a
    src/compiler/libcompiler.a
    src/util/libmesa_util.a
    src/util/libmesa_util_simd.a
    src/c11/impl/libmesa_util_c11.a
    src/util/blake3/libblake3.a
    src/intel/dev/libintel_dev.a
    src/intel/isl/libisl.a
    src/intel/isl/libisl_tiled_memcpy.a
    src/intel/isl/libisl_per_hw_ver40.a
    src/intel/isl/libisl_per_hw_ver50.a
    src/intel/isl/libisl_per_hw_ver60.a
    src/intel/isl/libisl_per_hw_ver70.a
    src/intel/isl/libisl_per_hw_ver75.a
    src/intel/isl/libisl_per_hw_ver80.a
    src/intel/isl/libisl_per_hw_ver90.a
    src/intel/isl/libisl_per_hw_ver110.a
    src/intel/isl/libisl_per_hw_ver120.a
    src/intel/isl/libisl_per_hw_ver125.a
    src/intel/isl/libisl_per_hw_ver200.a
    src/intel/isl/libisl_per_hw_ver300.a
    src/intel/isl/libisl_per_hw_ver350.a
    src/intel/compiler/libintel_compiler_nir.a
    src/intel/compiler/gen/libintel_compiler_gen.a
    src/intel/compiler/brw/libintel_compiler.a
    src/intel/compiler/jay/libintel_compiler_jay.a
)

OPTIONAL_TARGETS=(
    src/intel/isl/libisl_tiled_memcpy_sse41.a
    src/util/libmesa_util_clflush.a
    src/util/libmesa_util_clflushopt.a
)

generate_abi_header() {
    local bdir="$1"
    local mode="$2"
    local out_hdr="$bdir/garnet_mesa_abi_flags.h"
    python3 - "$bdir/compile_commands.json" "$out_hdr" "$mode" "$MESA_COMMIT" <<'PY'
import hashlib
import json
import shlex
import sys
from pathlib import Path

cc_path = Path(sys.argv[1])
out_hdr = Path(sys.argv[2])
mode = sys.argv[3]
commit = sys.argv[4]

entries = json.loads(cc_path.read_text())
nir_entry = None
for e in entries:
    out_rel = e.get("output", "")
    src_file = e.get("file", "")
    if out_rel.startswith("src/compiler/nir/libnir.a.p/") and src_file.endswith("/nir.c"):
        nir_entry = e
        break
if nir_entry is None:
    raise SystemExit("error: could not locate libnir nir.c entry in compile_commands.json")

args = shlex.split(nir_entry["command"])
defs = []
seen = set()
has_ndebug = False
for a in args:
    if not a.startswith("-D"):
        continue
    body = a[2:]
    if not body:
        continue
    if "=" in body:
        name, val = body.split("=", 1)
    else:
        name, val = body, "1"
    if name == "NDEBUG":
        has_ndebug = True
    if name in seen:
        continue
    seen.add(name)
    defs.append((name, val))

if mode == "debug" and has_ndebug:
    raise SystemExit("error: Debug Mesa build unexpectedly defined NDEBUG (nir_validate_shader would be a no-op)")
if mode == "release" and not has_ndebug:
    raise SystemExit("error: Release Mesa build unexpectedly omitted NDEBUG")

h = hashlib.sha256()
h.update(f"mode={mode}\ncommit={commit}\n".encode())
for name, val in sorted(defs):
    h.update(f"{name}={val}\n".encode())
abi_hash = int(h.hexdigest()[:16], 16)

lines = [
    "/* Auto-generated by intel/tools/build-nir-intel.sh from Mesa compile_commands.json.",
    f" * Build type: {mode} | Mesa commit: {commit}",
    " * Include this header BEFORE any Mesa NIR/Intel/BRW/Jay header to lock C/C++20 struct ABI.",
    " */",
    "#ifndef GARNET_MESA_ABI_FLAGS_H",
    "#define GARNET_MESA_ABI_FLAGS_H",
    "",
    f'#define GARNET_MESA_BUILD_TYPE "{mode}"',
    f'#define GARNET_MESA_COMMIT "{commit}"',
    f"#define GARNET_MESA_BUILD_DEBUG {1 if mode == 'debug' else 0}",
    f"#define GARNET_MESA_ABI_HASH 0x{abi_hash:016x}ULL",
    "",
]

if mode == "debug":
    lines += [
        "#ifdef NDEBUG",
        '#error "garnet_mesa_abi_flags.h (debug): compile without -DNDEBUG so nir_validate_shader stays active"',
        "#endif",
        "",
    ]

for name, val in defs:
    lines.append(f"#ifndef {name}")
    lines.append(f"#define {name} {val}")
    lines.append("#endif")

lines += [
    "",
    "/* Lock endianness macro expected by Mesa util/u_endian.h on x86_64/arm64 hosts. */",
    "#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)",
    "#ifndef UTIL_ARCH_LITTLE_ENDIAN",
    "#define UTIL_ARCH_LITTLE_ENDIAN 1",
    "#endif",
    "#ifndef UTIL_ARCH_BIG_ENDIAN",
    "#define UTIL_ARCH_BIG_ENDIAN 0",
    "#endif",
    "#endif",
    "",
    "#endif /* GARNET_MESA_ABI_FLAGS_H */",
    "",
]
out_hdr.write_text("\n".join(lines))
print(f"Generated {out_hdr} ({len(defs)} defines, debug={mode == 'debug'}, hash=0x{abi_hash:016x})")
PY
}

verify_zero_vtn_mda_meson() {
    local bdir="$1"
    python3 - "$bdir" "$MESON_BIN" <<'PY'
import json
import subprocess
import sys

bdir = sys.argv[1]
meson_bin = sys.argv[2]
targets = json.loads(subprocess.check_output([meson_bin, "introspect", "--targets", bdir]))
wanted = {
    "nir",
    "compiler",
    "mesa_util",
    "mesa_util_simd",
    "mesa_util_c11",
    "blake3",
    "intel_dev",
    "isl",
    "intel_compiler_nir",
    "intel_compiler_gen",
    "intel_compiler",
    "intel_compiler_jay",
}
checked = 0
for t in targets:
    if t.get("type") != "static library" or t.get("name") not in wanted:
        continue
    checked += 1
    for block in t.get("target_sources", []):
        for s in block.get("sources", []):
            if "src/compiler/spirv" in s or "libvtn" in s or "libmda" in s or "src/intel/mda" in s:
                raise SystemExit(f"FAIL: target {t['name']} includes forbidden source {s}")
        for p in block.get("parameters", []):
            if "libvtn" in p or "compiler/spirv" in p or "libmda" in p or "intel/mda" in p:
                raise SystemExit(f"FAIL: target {t['name']} references forbidden param {p}")

if checked < 10:
    raise SystemExit(f"FAIL: expected at least 10 compiler static targets, inspected only {checked}")
print(f"Meson dep proof PASS: {checked} compiler static targets have 0 spirv/libvtn/libmda dependencies")
PY
}

INTEL_RT_OPT="-Dintel-rt=enabled"
if [ "$UNAME_M" != "x86_64" ]; then
    INTEL_RT_OPT="-Dintel-rt=disabled"
fi

for mode in "${MODES[@]}"; do
    bdir="$OUT/$mode"
    echo "=== Configuring Mesa 27 standalone Intel compiler ($mode) in $bdir ==="
    rm -rf "$bdir"

    MESON_OPT_ARGS=()
    if [ "$mode" = "release" ] && [ "${NM_INTEL_OPT_BASELINE:-0}" != "1" ] && [ "$UNAME_M" = "x86_64" ]; then
        MESON_OPT_ARGS+=("-Dc_args=['-march=x86-64-v3']" "-Dcpp_args=['-march=x86-64-v3']")
    fi

    "$MESON_BIN" setup "$bdir" "$STAGED" \
        -Dbuildtype="$mode" \
        "${MESON_OPT_ARGS[@]}" \
        -Dgallium-drivers= \
        -Dvulkan-drivers=intel \
        -Dplatforms= \
        -Dvideo-codecs= \
        -Dllvm=disabled \
        -Dglx=disabled \
        -Degl=disabled \
        -Dgbm=disabled \
        -Dopengl=false \
        -Dgles1=disabled \
        -Dgles2=disabled \
        -Dspirv-tools=disabled \
        -Dvalgrind=disabled \
        -Dlibunwind=disabled \
        -Dxmlconfig=disabled \
        -Dbuild-tests=false \
        -Dshader-cache=disabled \
        -Dintel-elk=false \
        "$INTEL_RT_OPT"

    BUILD_TARGETS=("${BASE_TARGETS[@]}")
    for cand in "${OPTIONAL_TARGETS[@]}"; do
        if "$NINJA_BIN" -C "$bdir" -t query "$cand" >/dev/null 2>&1; then
            BUILD_TARGETS+=("$cand")
        fi
    done

    "$NINJA_BIN" -C "$bdir" "${BUILD_TARGETS[@]}"

    if [ -e "$bdir/src/compiler/spirv/libvtn.a" ]; then
        echo "FAIL: forbidden SPIR-V library libvtn.a was built in $bdir" >&2
        exit 1
    fi
    if [ -e "$bdir/src/intel/mda/libmda.a" ]; then
        echo "FAIL: forbidden MDA library libmda.a was built in $bdir" >&2
        exit 1
    fi

    verify_zero_vtn_mda_meson "$bdir"
    generate_abi_header "$bdir" "$mode"

    if [ "$mode" = "debug" ]; then
        if command -v nm >/dev/null 2>&1; then
            nir_nm_file="$bdir/.nir.nm"
            nm "$bdir/src/compiler/nir/libnir.a" > "$nir_nm_file" 2>/dev/null || true
            if ! grep -qE ' [Tt] _?nir_validate_shader$' "$nir_nm_file"; then
                rm -f "$nir_nm_file"
                echo "FAIL: debug libnir.a is missing non-no-op nir_validate_shader symbol" >&2
                exit 1
            fi
            rm -f "$nir_nm_file"
            echo "Debug validation proof PASS: nir_validate_shader is a real symbol in libnir.a"
        fi
    fi

    {
        for rel in "${BUILD_TARGETS[@]}"; do
            echo "$bdir/$rel"
        done
    } > "$bdir/nm_intel_mesa_compiler_libs.txt"

    echo "=== Built $mode zero-SPIR-V Intel Mesa compiler libraries OK: $bdir ==="
done
