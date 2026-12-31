# Security Policy

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

Report suspected vulnerabilities privately through [GitHub Private Vulnerability Reporting](https://github.com/InSnh-Gd/NativeMetal/security/advisories/new). Include:

- Affected component (`nm_mtlb_parser`, `air/compiler/bitcode/`, `nm_air_metadata`, or `air/compiler/air_to_nir/`)
- Commit SHA (`git rev-parse HEAD`) and host compiler / Mesa build configuration
- Minimal proof-of-concept `.metallib`, `.bc`, or `.ll` input and reproduction command
- Impact assessment (out-of-bounds read/write, integer overflow, uncontrolled recursion/memory exhaustion, or type confusion when parsing untrusted shader binaries)

We aim to acknowledge reports within 5 business days and coordinate a fix before public disclosure.

## Security-Critical Trust Boundaries

Because `air/` parses untrusted `.metallib` archives and LLVM/AIR bitcode inside graphics runtimes, security reports are highest priority when they affect:

- **`MTLB` & FAT32 container parsing** (`nm_mtlb_parser.cpp`): slice offsets/lengths, SHA-256 verification, reflection record bounds, and integer overflow checks.
- **Bitcode stream decoding** (`air/compiler/bitcode/`): VBR/abbreviation decoding, block nesting depth, record/type/value table bounds, `STRTAB` slicing, and DoS memory/time budgets.
- **AIR metadata & lowering** (`nm_air_metadata.cpp`, `air/compiler/air_to_nir/`): malformed function-constant, argument-buffer, descriptor-slot, or CFG inputs must fail closed with an explicit `NmAirStatus` error rather than triggering UB or memory corruption.

## Fuzzing & Sanitizer Posture

Standalone parser and bitcode tests run under Clang `AddressSanitizer` and `UndefinedBehaviorSanitizer` (`make -C air/tests all`), alongside a `libFuzzer` target (`make -C air/tests fuzz-libfuzzer`) for untrusted container and bitstream inputs.
