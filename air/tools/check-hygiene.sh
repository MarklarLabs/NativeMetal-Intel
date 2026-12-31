#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Generic public-repository hygiene and backend-neutrality gate for NativeMetal (air/).
set -euo pipefail

TARGET=${1:-$(git rev-parse --show-toplevel)}
SCRIPT_REL="air/tools/check-hygiene.sh"
MAX_CPP_LINES=3500

echo "=== 1. Local home-directory path scan (air/ & governance) ==="
home_hits=$(git -C "$TARGET" grep -nE '(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)' \
  -- 'air/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-air.yml' \
  '.github/CODEOWNERS' '.github/PULL_REQUEST_TEMPLATE.md' '.github/ISSUE_TEMPLATE/' \
  ':!*.patch' ':!air/tests/*' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '/Users/Shared/|/Users/runner/|/home/runner/' || true)
if [ -n "$home_hits" ]; then
  printf '%s\n' "$home_hits"
  echo "FAIL: hardcoded personal home-directory path found in tracked air/ or governance files" >&2
  exit 1
fi
echo "PASS: no personal home-directory paths (0 hits)"

echo "=== 2. RFC 1918 private IPv4 address scan (air/ & governance) ==="
rfc1918_re='(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)'
if git -C "$TARGET" grep -nE "$rfc1918_re" \
  -- 'air/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-air.yml' \
  '.github/ISSUE_TEMPLATE/' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: RFC 1918 private IPv4 literal found in tracked air/ or governance files" >&2
  exit 1
fi
echo "PASS: no RFC 1918 private IPv4 literals (0 hits)"

echo "=== 3. Hardcoded Homebrew prefix scan (air/ & governance) ==="
if git -C "$TARGET" grep -nE '/[o]pt/homebrew' \
  -- 'air/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-air.yml' \
  '.github/PULL_REQUEST_TEMPLATE.md' '.github/ISSUE_TEMPLATE/' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: hardcoded Homebrew prefix found in tracked air/ or governance files" >&2
  exit 1
fi
echo "PASS: no hardcoded Homebrew prefixes (0 hits)"

echo "=== 4. Zero-SPIR-V / zero-libvtn / zero-libLLVM / zero-backend-header scan ==="
forbidden_hits=$(git -C "$TARGET" grep -nE '(0x07230203|0x03022307|spirv_to_nir|libvtn|llvm/IR/|libLLVM|aco_nir_call_attribs\.h|aco_interface\.h|brw_compiler\.h|jay\.h)' \
  -- 'air/compiler/' ':!*.md' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '^[^:]+:[0-9]+:[[:space:]]*(//|/\*|\*)' || true)
if [ -n "$forbidden_hits" ]; then
  printf '%s\n' "$forbidden_hits"
  echo "FAIL: forbidden SPIR-V / libvtn / libLLVM / backend compiler header found in air/compiler/" >&2
  exit 1
fi
echo "PASS: air/compiler/ has zero SPIR-V, libvtn, libLLVM, or backend-specific header references"

echo "=== 5. Zero proprietary legacy naming scan (air/) ==="
prop_re='(\b[Gg]arnet[A-Za-z0-9_]*\b|\bGARNET_[A-Za-z0-9_]*\b|\bgm_[A-Za-z0-9_]+\b|\bGM_[A-Za-z0-9_]+\b|\bGm[A-Z][A-Za-z0-9_]*\b|\bkGm[A-Z][A-Za-z0-9_]*\b|\brdna4[A-Za-z0-9_]*\b|\bnamespace[[:space:]]+gm\b|\bgm::air\b)'
prop_paths=('air/')
if [ ! -d "$TARGET/amd" ] && [ ! -d "$TARGET/intel" ]; then
  prop_paths+=('AGENTS.md')
fi
prop_hits=$(git -C "$TARGET" grep -nE "$prop_re" -- "${prop_paths[@]}" ":!$SCRIPT_REL" 2>/dev/null || true)
if [ -n "$prop_hits" ]; then
  printf '%s\n' "$prop_hits"
  echo "FAIL: legacy proprietary identifier found in tracked ${prop_paths[*]} files" >&2
  exit 1
fi
echo "PASS: zero legacy proprietary identifiers in ${prop_paths[*]} (0 hits)"

echo "=== 6. Modular file-size ceiling scan (<= ${MAX_CPP_LINES} lines per air/compiler/*.cpp) ==="
oversized=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  lines=$(wc -l < "$TARGET/$rel")
  if [ "$lines" -gt "$MAX_CPP_LINES" ]; then
    echo "FAIL: $rel has $lines lines (limit: $MAX_CPP_LINES)" >&2
    oversized=1
  fi
done < <(git -C "$TARGET" ls-files -- 'air/compiler/*.cpp' 'air/compiler/**/*.cpp')
if [ "$oversized" -ne 0 ]; then
  exit 1
fi
echo "PASS: every tracked air/compiler/ .cpp unit is <= ${MAX_CPP_LINES} lines"

echo "=== 7. Shell syntax validation (bash -n) ==="
sh_checked=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  bash -n "$TARGET/$rel"
  sh_checked=$((sh_checked + 1))
done < <(git -C "$TARGET" ls-files -- 'air/*.sh' 'air/**/*.sh')
echo "PASS: bash -n clean across $sh_checked tracked shell script(s)"
