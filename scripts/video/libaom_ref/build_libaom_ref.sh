#!/usr/bin/env bash
# Build libaom's decoder (BSD-2-Clause) as plain C, the reference for our AV1 decoder (Plans/PLAN-AV1-Decoder.md):
# aomdec (--md5 / --rawvideo per frame) and the inspect example (CONFIG_INSPECTION: per-frame mode info as JSON), with
# stage_hooks.patch applied (av1_ref_stage_hook: per-stage pixel oracles in av1hdr_dump; od_ec_trace_fp: the symbol
# trace of AV1_SYM_TRACE; decoding unchanged).
# Generic C target (no SIMD), single thread, no encoder.
#   bash build_libaom_ref.sh <libaom source dir (tag v3.15.3)> <build dir>
# Needs CMake and Perl on PATH and Visual Studio (2026 = generator "Visual Studio 18 2026").
# Heavy on CPU for a few minutes: check the board first (board_preflight.py).
set -euo pipefail
SRC="$1"; BUILD="$2"
GEN="${LIBAOM_REF_GENERATOR:-Visual Studio 18 2026}"
# Stage hooks (diagnostics only: a function pointer called with the frame after each decode stage, for per-stage oracles)
HERE0="$(cd "$(dirname "$0")" && pwd)"
if git -C "$SRC" apply --reverse --check "$HERE0/stage_hooks.patch" 2>/dev/null; then echo "stage hooks already applied"
else git -C "$SRC" apply "$HERE0/stage_hooks.patch"; fi
cmake -S "$SRC" -B "$BUILD" -G "$GEN" -A x64 \
  -DAOM_TARGET_CPU=generic -DCONFIG_AV1_ENCODER=0 -DCONFIG_MULTITHREAD=0 -DCONFIG_INSPECTION=1 \
  -DENABLE_TESTS=0 -DENABLE_DOCS=0 -DENABLE_TOOLS=0 -DENABLE_EXAMPLES=1
cmake --build "$BUILD" --config Release --target aomdec inspect -- -maxCpuCount:2
ls -la "$BUILD/Release/"aomdec.exe "$BUILD/Release/"inspect.exe

# cdf_dump: libaom's default FRAME_CONTEXT (4 q contexts) + field layout, compiled against the build above.
VCVARS="$("/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe" -latest -property installationPath)/VC/Auxiliary/Build/vcvars64.bat"
HERE="$(cd "$(dirname "$0")" && pwd -W)"
SRCW="$(cd "$SRC" && pwd -W)"; BUILDW="$(cd "$BUILD" && pwd -W)"
py -3 "$HERE0/gen_libaom_statics.py" "$SRC" "$BUILD/libaom_statics.h"   # reconintra.c's static tables for av1tables_dump
BAT="$BUILD/cdf_dump_build.bat"
printf '@call "%s" >nul\r\ncl /nologo /O2 /MD /I"%s" /I"%s" "%s/cdf_dump.c" /Fe"%s/Release/cdf_dump.exe" /Fo"%s/" "%s/Release/aom.lib"\r\n' \
  "$(cygpath -w "$VCVARS")" "$SRCW" "$BUILDW" "$HERE" "$BUILDW" "$BUILDW" "$BUILDW" > "$BAT"
printf 'cl /nologo /O2 /MD /I"%s" /I"%s" "%s/av1hdr_dump.c" /Fe"%s/Release/av1hdr_dump.exe" /Fo"%s/" "%s/Release/aom.lib"\r\n' \
  "$SRCW" "$BUILDW" "$HERE" "$BUILDW" "$BUILDW" "$BUILDW" >> "$BAT"
printf 'cl /nologo /O2 /MD /I"%s" /I"%s" "%s/av1tables_dump.c" /Fe"%s/Release/av1tables_dump.exe" /Fo"%s/" "%s/Release/aom.lib"\r\n' \
  "$SRCW" "$BUILDW" "$HERE" "$BUILDW" "$BUILDW" "$BUILDW" >> "$BAT"
printf 'cl /nologo /O2 /MD /I"%s" /I"%s" "%s/itx_dump.c" /Fe"%s/Release/itx_dump.exe" /Fo"%s/" "%s/Release/aom.lib"\r\n' \
  "$SRCW" "$BUILDW" "$HERE" "$BUILDW" "$BUILDW" "$BUILDW" >> "$BAT"
cmd //c "$(cygpath -w "$BAT")"
ls -la "$BUILD/Release/cdf_dump.exe" "$BUILD/Release/av1hdr_dump.exe" "$BUILD/Release/av1tables_dump.exe" "$BUILD/Release/itx_dump.exe"
# Tables for the decoder:  "$BUILD/Release/av1tables_dump.exe" > <repo>/SpawnDev.Codecs/Video/Av1/Decoder/Av1Tables.g.cs
