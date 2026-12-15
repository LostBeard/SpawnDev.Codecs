"""Generate SpawnDev.Codecs/Video/Vp9/Decoder/Vp9ItxHbd1d.g.cs: libvpx v1.17.0's high-bit-depth 1-D inverse transforms
(vpx_dsp/inv_txfm.c: vpx_highbd_iadst4_c, vpx_highbd_idct4_c, vpx_highbd_iadst8_c, vpx_highbd_idct8_c,
vpx_highbd_iadst16_c, vpx_highbd_idct16_c, highbd_idct32_c) as ILGPU-callable C#, statement for statement (no hand
transcription). libvpx is BSD-3-Clause (see NOTICE.md).

Usage: make_vp9_highbd_itx.py <libvpx src dir> <out .cs>

Translation:
- tran_low_t is int32, tran_high_t is int64 (libvpx's CONFIG_VP9_HIGHBITDEPTH build); HIGHBD_WRAPLOW(x, bd) is
  (int32_t)x (no CONFIG_EMULATE_HARDWARE): (int)(x); dct_const_round_shift is ROUND_POWER_OF_TWO(x, 14) on int64: Rs(x).
- input[k] reads the scratch at s[i + k], output[k] writes s[o + k] (every function reads its whole input before its
  first output store, so i == o is fine, as libvpx's in-place call vpx_highbd_idct4_c(step1, step1, bd)).
- Local arrays (step, step1, step2) become scalars name_k. The one nested call (idct8 -> idct4 on step1[0..3]) stores
  them to the scratch at t, calls Idct4(s, t, t, ...), and reloads them.
- The early exits (detect_invalid_highbd_input: |input| >= 1 << 25 gives zeros; iadst's all-zero input) become one
  flag and an if / else: no early return (the WGSL structurizer copies code at early exits).
- cospi_k_64 / sinpi_k_9 come from vpx_dsp/txfm_common.h as constants.
"""
import os, re, sys


def ix(e):
    """A constant C index expression (integer division)."""
    return int(eval(e.replace('/', '//')))

src, out = sys.argv[1], sys.argv[2]
code = open(os.path.join(src, 'vpx_dsp', 'inv_txfm.c'), encoding='utf-8').read().replace('\r\n', '\n')
common = open(os.path.join(src, 'vpx_dsp', 'txfm_common.h'), encoding='utf-8').read()
consts = re.findall(r'static const tran_coef_t ((?:cospi_\d+_64|sinpi_\d_9)) = (-?\d+);', common)
assert len(consts) >= 35, len(consts)

WANT = [('vpx_highbd_iadst4_c', 'Iadst4', 4), ('vpx_highbd_idct4_c', 'Idct4', 4), ('vpx_highbd_iadst8_c', 'Iadst8', 8),
        ('vpx_highbd_idct8_c', 'Idct8', 8), ('vpx_highbd_iadst16_c', 'Iadst16', 16), ('vpx_highbd_idct16_c', 'Idct16', 16),
        ('highbd_idct32_c', 'Idct32', 32)]


def body_of(name):
    m = re.search(r'^(?:static )?void ' + re.escape(name) + r'\(const tran_low_t \*input, tran_low_t \*output,\s*int bd\) \{\n(.*?)^\}',
                  code, re.S | re.M)
    assert m, name
    b = m.group(1)
    b = re.sub(r'#if CONFIG_COEFFICIENT_RANGE_CHECKING.*?#endif[^\n]*\n', '', b, flags=re.S)
    b = re.sub(r'/\*.*?\*/', '', b, flags=re.S)
    b = re.sub(r'//[^\n]*', '', b)
    return b


def statements(b):
    """Top-level statements; an `if (...) { ... }` block is returned whole."""
    out, i, n = [], 0, len(b)
    while i < n:
        while i < n and b[i] in ' \n\t':
            i += 1
        if i >= n:
            break
        if b.startswith('if (', i):
            j = b.index('{', i)
            depth, k = 1, j + 1
            while depth:
                depth += {'{': 1, '}': -1}.get(b[k], 0)
                k += 1
            out.append(b[i:k])
            i = k
            continue
        j = b.index(';', i)
        out.append(b[i:j].strip())
        i = j + 1
    return [re.sub(r'\s+', ' ', s).strip() for s in out if s.strip()]


def expr(e, arrays):
    e = e.replace('(tran_high_t)', '(long)').replace('(tran_low_t)', '(int)')
    for _ in range(4):
        e = re.sub(r'HIGHBD_WRAPLOW\(((?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*), bd\)', r'(int)(\1)', e)
    e = e.replace('dct_const_round_shift(', 'Rs(')
    e = re.sub(r'\binput\[([^\]]+)\]', lambda m: f's[i + {ix(m.group(1))}]', e)
    for a in arrays:
        e = re.sub(r'\b' + a + r'\[([^\]]+)\]', lambda m, a=a: f'{a}_{ix(m.group(1))}', e)
    assert 'HIGHBD_WRAPLOW' not in e and '[' not in e.replace('s[i + ', '').replace(']', '', e.count('s[i + ')), e
    return e


def translate(cname, csname, size):
    stmts = statements(body_of(cname))
    arrays, decls, pre, body = [], [], [], []
    zero_check = None
    for st in stmts:
        if st == '(void)bd':
            continue
        if st.startswith('if (detect_invalid_highbd_input('):
            continue
        if st.startswith('if (!('):
            zero_check = re.match(r'if \(!\((.*?)\)\) \{', st).group(1)
            continue
        m = re.fullmatch(r'(tran_low_t|tran_high_t) (.+)', st)
        if m and '[' in m.group(2) and '=' not in m.group(2):
            for part in m.group(2).split(','):
                mm = re.fullmatch(r'\s*(\w+)\[(\d+)\]\s*', part)
                arrays.append(mm.group(1))
                decls.append('int ' + ', '.join(f'{mm.group(1)}_{k} = 0' for k in range(int(mm.group(2)))) + ';')
            continue
        if m and '=' in m.group(2):   # tran_low_t x0 = input[7] (read before the checks, as in libvpx)
            t = 'int' if m.group(1) == 'tran_low_t' else 'long'
            pre.append(f'{t} {expr(m.group(2), arrays)};')
            continue
        if m:
            t = 'int' if m.group(1) == 'tran_low_t' else 'long'
            decls.append(f'{t} ' + ', '.join(f'{v.strip()} = 0' for v in m.group(2).split(',')) + ';')
            continue
        mm = re.fullmatch(r'vpx_highbd_idct4_c\(step1, step1, bd\)', st)
        if mm:
            body.append('for (int k = 0; k < 4; k++) s[t + k] = k == 0 ? step1_0 : k == 1 ? step1_1 : k == 2 ? step1_2 : step1_3;')
            body.append('Idct4(s, t, t, t + 4);')
            body.append('step1_0 = s[t]; step1_1 = s[t + 1]; step1_2 = s[t + 2]; step1_3 = s[t + 3];')
            continue
        mm = re.fullmatch(r'output\[([^\]]+)\] = (.+)', st)
        if mm:
            body.append(f's[o + {ix(mm.group(1))}] = {expr(mm.group(2), arrays)};')
            continue
        mm = re.fullmatch(r'([\w\[\]]+) = (.+)', st)
        if mm:
            lhs = expr(mm.group(1), arrays)
            body.append(f'{lhs} = {expr(mm.group(2), arrays)};')
            continue
        raise SystemExit(f'{cname}: unhandled statement: {st}')
    cond = f'Invalid(s, i, {size})'
    if zero_check:
        cond += f' || ({zero_check}) == 0'
    lines = [f'    /// <summary>libvpx {cname} (generated).</summary>',
             f'    public static void {csname}(ArrayView<int> s, int i, int o, int t)', '    {']
    lines += ['        ' + l for l in pre + decls]
    lines.append(f'        if ({cond})')
    lines.append(f'            for (int k = 0; k < {size}; k++) s[o + k] = 0;')
    lines.append('        else')
    lines.append('        {')
    lines += ['            ' + l for l in body]
    lines.append('        }')
    lines.append('    }')
    return '\n'.join(lines)


parts = [translate(*w) for w in WANT]
const_lines = '\n'.join(f'    private const long {"".join(p.capitalize() for p in n.split("_"))} = {v};' for n, v in consts)
text = f'''// <auto-generated> by scripts/video/make_vp9_highbd_itx.py from libvpx v1.17.0 vpx_dsp/inv_txfm.c and txfm_common.h
// (BSD-3-Clause; see NOTICE.md). Do not edit. </auto-generated>
//
// libvpx's high-bit-depth 1-D inverse transforms (profiles 2 and 3), statement for statement: tran_low_t int32,
// tran_high_t int64; input[k] = s[i + k], output[k] = s[o + k]; t = free scratch for idct8's in-place idct4.

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp9.Decoder;

/// <summary>libvpx vpx_highbd_* 1-D inverse transforms (generated).</summary>
internal static class Vp9ItxHbd1d
{{
{const_lines}

    /// <summary>dct_const_round_shift: ROUND_POWER_OF_TWO(x, DCT_CONST_BITS = 14) on tran_high_t (int64).</summary>
    private static long Rs(long x) => (x + (1L << 13)) >> 14;

    /// <summary>detect_invalid_highbd_input: an input of magnitude 1 &lt;&lt; 25 or more (HIGHBD_VALID_TXFM_MAGNITUDE_RANGE).</summary>
    private static bool Invalid(ArrayView<int> s, int i, int n)
    {{
        bool bad = false;
        for (int k = 0; k < n; k++)
        {{
            int v = s[i + k];
            bad |= (v < 0 ? -v : v) >= (1 << 25);
        }}
        return bad;
    }}

{chr(10).join(p + chr(10) for p in parts)}}}
'''
# constants are referenced by their C names: map cospi_16_64 -> Cospi1664 etc.
for n, _ in consts:
    text = re.sub(r'\b' + n + r'\b', ''.join(p.capitalize() for p in n.split('_')), text)
open(out, 'w', encoding='utf-8', newline='\n').write(text)
print('ok', len(text.splitlines()), 'lines')
