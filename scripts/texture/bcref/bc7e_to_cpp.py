"""bc7e.ispc (Binomial LLC, Apache 2.0; https://github.com/richgel999/bc7enc_rdo) as C++ with one lane: bc7e_to_cpp.py <bc7e.ispc> <bc7e.cpp>

bc7e's results do not depend on the number of lanes, so one lane gives the blocks that ispc's build gives on targets without fused multiply-add (SSE2, SSE4, AVX) and without
--opt=fast-math. It is meant to be included in a namespace, after math.h, stdint.h and string.h. The text is only changed where ispc's language differs: the rate qualifiers go, cif / cfor / foreach become if / for, and functions that exist once for uniform and
once for varying values are kept once. min, max and clamp behave as ispc's (an x86 min or max gives its second value when one of them is no number).
"""
import re
import sys

HEAD = """// made by bc7e_to_cpp.py from bc7e.ispc
#define assert(x) ((void)0)
#undef min
#undef max
template <class T> static inline T min(T a, T b) { return a < b ? a : b; }
template <class T> static inline T max(T a, T b) { return a > b ? a : b; }
template <class T> static inline T clamp(T v, T low, T high) { return min(max(v, low), high); }
template <class T> static inline T select(bool c, T a, T b) { return c ? a : b; }
static inline float abs(float v) { return ::fabsf(v); }
static inline float floor(float v) { return ::floorf(v); }
static inline float sqrt(float v) { return ::sqrtf(v); }
"""


def main(source, target):
    text = open(source, encoding="utf-8").read().replace("\r\n", "\n")
    text = re.sub(r"(?m)^typedef .*\n", "", text)
    text = re.sub(r"(?m)^#pragma ignore.*\n|^[ \t]+#pragma ignore.*\n", "", text)
    text = re.sub(r"\b(uniform|varying)\b ?", "", text)
    text = re.sub(r"\bint64\b", "int64_t", text)
    text = re.sub(r"\bcif\b", "if", text)
    text = re.sub(r"\bcfor\b", "for", text)
    text, n = re.subn(r"foreach \((\w+) = 0 \.\.\. (\w+)\)", r"for (uint32_t \1 = 0; \1 < \2; \1++)", text)
    assert n == 1
    text = re.sub(r"(?m)^export ", "", text)
    text = re.sub(r"(?m)^(\s*(?:bc7_optimization_results|color_cell_compressor_results) (?!\*)\w+);", r"\1 = {};", text)
    # one definition for each function
    seen, out, at = set(), [], 0
    for m in re.finditer(r"(?m)^(?:static|void)\b[^;{=]*\([^;{]*\)\s*\{", text):
        if m.start() < at:
            continue
        end, depth = m.end(), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        signature = re.sub(r"\s+", "", text[m.start():m.end()])
        out.append(text[at:m.start()])
        if signature not in seen:
            out.append(text[m.start():end])
        seen.add(signature)
        at = end
    out.append(text[at:])
    open(target, "w", encoding="utf-8", newline="\n").write(HEAD + "".join(out))


main(*sys.argv[1:3])
