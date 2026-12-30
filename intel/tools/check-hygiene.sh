#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Public-repository hygiene and zero-SPIR-V / zero-LLVM / zero-DRM gate for intel/.
set -euo pipefail

TARGET=${1:-$(git rev-parse --show-toplevel)}
SCRIPT_REL="intel/tools/check-hygiene.sh"
MAX_CPP_LINES=2000

echo "=== 1. Local home-directory path scan (intel/) ==="
home_hits=$(git -C "$TARGET" grep -nE '(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)' \
  -- 'intel/' 'AGENTS.md' 'README.md' ':!*.patch' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '/Users/Shared/|/Users/runner/|/home/runner/' || true)
if [ -n "$home_hits" ]; then
  printf '%s\n' "$home_hits"
  echo "FAIL: hardcoded personal home-directory path found in tracked intel/ files" >&2
  exit 1
fi
echo "PASS: no personal home-directory paths (0 hits)"

echo "=== 2. RFC 1918 private IPv4 address scan (intel/) ==="
rfc1918_re='(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)'
if git -C "$TARGET" grep -nE "$rfc1918_re" -- 'intel/' 'AGENTS.md' 'README.md' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: RFC 1918 private IPv4 literal found in tracked intel/ files" >&2
  exit 1
fi
echo "PASS: no RFC 1918 private IPv4 literals (0 hits)"

echo "=== 3. Zero-SPIR-V / zero-libLLVM / zero-DRM scan (intel/compiler/) ==="
forbidden_hits=$(git -C "$TARGET" grep -nE '(0x07230203|0x03022307|spirv_to_nir|libvtn|llvm/IR/|libLLVM|xf86drm\.h|drmIoctl)' \
  -- 'intel/compiler/' 'intel/include/' ':!*.md' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '^[^:]+:[0-9]+:[[:space:]]*(//|/\*|\*)' || true)
if [ -n "$forbidden_hits" ]; then
  printf '%s\n' "$forbidden_hits"
  echo "FAIL: forbidden SPIR-V / libvtn / libLLVM / DRM reference found in intel/" >&2
  exit 1
fi
echo "PASS: intel/compiler/ & intel/include/ have zero SPIR-V, libvtn, libLLVM, or DRM references"

echo "=== 4. Zero proprietary legacy naming scan (intel/) ==="
prop_re='(\b[Gg]arnet[A-Za-z0-9_]*\b|\bGARNET_[A-Za-z0-9_]*\b|\bgm_[A-Za-z0-9_]+\b|\bGM_[A-Za-z0-9_]+\b|\bGm[A-Z][A-Za-z0-9_]*\b|\bkGm[A-Z][A-Za-z0-9_]*\b|\brdna4[A-Za-z0-9_]*\b|\bnamespace[[:space:]]+gm\b|\bgm::air\b)'
prop_hits=$(git -C "$TARGET" grep -nE "$prop_re" -- 'intel/' ":!$SCRIPT_REL" 2>/dev/null || true)
if [ -n "$prop_hits" ]; then
  printf '%s\n' "$prop_hits"
  echo "FAIL: legacy proprietary identifier found in tracked intel/ files" >&2
  exit 1
fi
echo "PASS: zero legacy proprietary identifiers in intel/ (0 hits)"

echo "=== 5. Modular file-size ceiling scan (< ${MAX_CPP_LINES} lines per .cpp) ==="
oversized=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  lines=$(wc -l < "$TARGET/$rel")
  if [ "$lines" -ge "$MAX_CPP_LINES" ]; then
    echo "FAIL: $rel has $lines lines (limit: < $MAX_CPP_LINES)" >&2
    oversized=1
  fi
done < <(git -C "$TARGET" ls-files -- 'intel/*.cpp' 'intel/**/*.cpp')
if [ "$oversized" -ne 0 ]; then
  exit 1
fi
echo "PASS: every tracked intel/ .cpp unit is < ${MAX_CPP_LINES} lines"

echo "=== 6. Shell syntax validation (bash -n) ==="
sh_checked=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  bash -n "$TARGET/$rel"
  sh_checked=$((sh_checked + 1))
done < <(git -C "$TARGET" ls-files -- 'intel/*.sh' 'intel/**/*.sh')
echo "PASS: bash -n clean across $sh_checked tracked shell script(s)"
