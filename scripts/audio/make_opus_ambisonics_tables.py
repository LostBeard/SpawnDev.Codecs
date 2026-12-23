"""OpusAmbisonicsMatrices.cs from libopus src/mapping_matrix.c (BSD 3-Clause): the matrices of opus_projection_ambisonics_encoder_create, column by column, as int16.

Usage: python -I make_opus_ambisonics_tables.py <libopus source> <repo root>
"""
import os
import re
import sys

source = open(os.path.join(sys.argv[1], 'src', 'mapping_matrix.c'), encoding='utf-8').read()
names = ['foa', 'soa', 'toa', 'fourthoa', 'fifthoa']
table, sizes = {}, {}
for name in names:
    for way in 'mixing', 'demixing':
        rows, columns, gain = map(int, re.search(rf'mapping_matrix_{name}_{way} = {{ (\d+), (\d+), (-?\d+) }}', source).groups())
        numbers = re.search(rf'mapping_matrix_{name}_{way}_data\[(\d+)\] = {{(.*?)}}', source, re.S)
        values = [int(v) for v in re.findall(r'-?\d+', numbers.group(2))]
        assert rows == columns and len(values) == rows * columns == int(numbers.group(1)) and all(-32768 <= v <= 32767 for v in values), (name, way)
        table[name, way], sizes[name, way] = values, (rows, gain)
    assert sizes[name, 'mixing'][0] == sizes[name, 'demixing'][0] and sizes[name, 'mixing'][1] == 0


def lines(values):
    out, line = [], '       '
    for v in values:
        if len(line) + len(str(v)) + 2 > 190:
            out.append(line)
            line = '       '
        line += f' {v},'
    return '\n'.join(out + [line])


order = {'foa': 'First', 'soa': 'Second', 'toa': 'Third', 'fourthoa': 'Fourth', 'fifthoa': 'Fifth'}
text = '''// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The matrices of ambisonics with a matrix (channel mapping family 3): made by scripts/audio/make_opus_ambisonics_tables.py from libopus src/mapping_matrix.c. BSD 3-Clause, NOTICE.md.

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>What the channels of ambisonics are multiplied with before they are coded, and after they are decoded.</summary>
internal static class OpusAmbisonicsMatrices
{
    /// <summary>The matrices for (<paramref name="orderPlusOne"/>)^2 channels and a stereo pair: how many channels that is, the gain of the second one (1/256 dB), and both, column by column (1.0 = 32768).</summary>
    public static (int Size, int GainQ8, short[] Mixing, short[] Demixing) Of(int orderPlusOne) => orderPlusOne switch
    {
'''
for i, name in enumerate(names):
    text += f'        {i + 2} => ({sizes[name, "demixing"][0]}, {sizes[name, "demixing"][1]}, {order[name]}Mixing.ToArray(), {order[name]}Demixing.ToArray()),\n'
text += '        _ => throw new ArgumentOutOfRangeException(nameof(orderPlusOne)),\n    };\n'
for name in names:
    for way in 'mixing', 'demixing':
        text += f'\n    private static ReadOnlySpan<short> {order[name]}{way.capitalize()} => new short[]\n    {{\n{lines(table[name, way])}\n    }};\n'
text += '}\n'
path = os.path.join(sys.argv[2], 'SpawnDev.Codecs', 'Audio', 'Opus', 'OpusAmbisonicsMatrices.cs')
open(path, 'w', encoding='utf-8', newline='\n').write(text)
print(path, len(text), 'characters,', {k: v for k, v in sizes.items()})
