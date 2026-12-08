# SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
#
# Prints the constants of Vp8lIntLog (SpawnDev.Codecs/Images/WebP/Lossless/Vp8lIntLog.cs): ln(1 + i / 64) for i = 0..63
# and ln 2, each as an unsigned 128-bit fixed-point number with 122 fraction bits (Q122), rounded to nearest, written as
# (hi, lo) 64-bit halves. Python's decimal at 80 significant digits (~265 bits) is far beyond the 122 bits kept.
#
# usage: python make_vp8l_intlog_table.py   (paste the output into Vp8lIntLog.LnTable)

from decimal import Decimal, getcontext

getcontext().prec = 80
SCALE = Decimal(2) ** 122


def q122(x):
    v = int((x * SCALE).to_integral_value())   # round half even at 80 digits: the exact value is never a tie
    assert 0 <= v < (1 << 128)
    return v >> 64, v & ((1 << 64) - 1)


rows = []
for i in range(64):
    rows.append(q122((Decimal(1) + Decimal(i) / Decimal(64)).ln()))
rows.append(q122(Decimal(2).ln()))
print('    internal static readonly ulong[] LnTable =')
print('    {')
for k, (hi, lo) in enumerate(rows):
    label = f'ln(1 + {k} / 64)' if k < 64 else 'ln 2'
    print(f'        0x{hi:016X}UL, 0x{lo:016X}UL,   // {label}')
print('    };')
