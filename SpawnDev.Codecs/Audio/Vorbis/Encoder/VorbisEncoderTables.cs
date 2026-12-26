// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The tables of libvorbis's encoder (BSD-3-Clause): setup templates, codebooks, psychoacoustic curves. scripts/audio/make_vorbis_encoder_tables.py takes them from libvorbis's headers and
// writes them as one tree of values; its layout is described there.

using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>A static codebook of libvorbis (static_codebook).</summary>
internal sealed class VorbisStaticBook
{
    public int Dim, Entries, MapType, QuantMin, QuantDelta, QuantBits;
    public bool SequenceP;
    public byte[] Lengths = Array.Empty<byte>();
    public int[] QuantList = Array.Empty<int>();
}

internal sealed class VorbisEncoderTables
{
    /// <summary>A number, an array of numbers, a list, or null.</summary>
    internal readonly struct Value
    {
        private readonly object? _value;
        private Value(object? value) => _value = value;

        public bool IsNull => _value == null;
        public int Count => _value is Array a ? a.Length : 0;
        public double Number => _value is double d ? d : (int)_value!;
        public int Int => _value is int i ? i : checked((int)(double)_value!);
        public float Float => (float)Number;
        public byte[] Bytes => (byte[])_value!;
        public float[] Floats => (float[])_value!;
        public int[] Ints => _value as int[] ?? Array.ConvertAll((double[])_value!, v => checked((int)v));
        public double[] Doubles => _value as double[] ?? Array.ConvertAll((int[])_value!, v => (double)v);

        /// <summary>An element of a list or of an array.</summary>
        public Value this[int i] => _value switch { Value[] list => list[i], int[] ints => new(ints[i]), double[] doubles => new(doubles[i]), _ => throw new InvalidDataException("No list.") };

        public static Value Read(ReadOnlySpan<byte> data, ref int at)
        {
            byte tag = data[at++];
            if (tag == 'N') return default;
            if (tag == 'D')
            {
                double number = BinaryPrimitives.ReadDoubleLittleEndian(data[at..]);
                at += 8;
                return new(number);
            }
            int n = BinaryPrimitives.ReadInt32LittleEndian(data[at..]);
            at += 4;
            switch ((char)tag)
            {
                case 'I': return new(n);
                case 'B':
                    at += n;
                    return new(data.Slice(at - n, n).ToArray());
                case 'A':
                    at += 4 * n;
                    return new(MemoryMarshal.Cast<byte, int>(data.Slice(at - 4 * n, 4 * n)).ToArray());
                case 'F':
                    at += 4 * n;
                    return new(MemoryMarshal.Cast<byte, float>(data.Slice(at - 4 * n, 4 * n)).ToArray());
                case 'R':
                    at += 8 * n;
                    return new(MemoryMarshal.Cast<byte, double>(data.Slice(at - 8 * n, 8 * n)).ToArray());
                case 'L':
                    var list = new Value[n];
                    for (int i = 0; i < n; i++) list[i] = Read(data, ref at);
                    return new(list);
                default: throw new InvalidDataException("The tables of the Vorbis encoder are damaged.");
            }
        }
    }

    private static readonly Lazy<VorbisEncoderTables> s_tables = new(() => new VorbisEncoderTables());

    /// <summary>The tables, read when they are first asked for.</summary>
    public static VorbisEncoderTables Instance => s_tables.Value;

    public readonly VorbisStaticBook[] Books;
    /// <summary>libvorbis's setup_list; the fields of a template are <see cref="VorbisTemplateField"/>.</summary>
    public readonly Value Templates;
    /// <summary>_psy_info_template, the fields of vorbis_info_psy in order.</summary>
    public readonly Value PsyTemplate;
    /// <summary>The absolute threshold of hearing in dB, eight steps an octave from 11.6 Hz (masking.h ATH).</summary>
    public readonly float[] Ath;
    /// <summary>17 bands x 6 levels x 56 eighths of an octave (masking.h tonemasks).</summary>
    public readonly float[] ToneMasks;
    private readonly int[] _windows;

    private VorbisEncoderTables()
    {
        using var file = typeof(VorbisEncoderTables).Assembly.GetManifestResourceStream("SpawnDev.Codecs.VorbisEncoderTables")
            ?? throw new InvalidOperationException("The tables of the Vorbis encoder are missing from the assembly.");
        using var unpacked = new MemoryStream();
        using (var gz = new GZipStream(file, CompressionMode.Decompress)) gz.CopyTo(unpacked);
        int at = 0;
        var root = Value.Read(unpacked.GetBuffer().AsSpan(0, (int)unpacked.Length), ref at);
        Books = new VorbisStaticBook[root[0].Count];
        for (int i = 0; i < Books.Length; i++)
        {
            var b = root[0][i];
            Books[i] = new VorbisStaticBook
            {
                Dim = b[0].Int, Lengths = b[1].Bytes, Entries = b[1].Bytes.Length, MapType = b[2].Int, QuantMin = b[3].Int, QuantDelta = b[4].Int, QuantBits = b[5].Int, SequenceP = b[6].Int != 0,
                QuantList = b[7].IsNull ? Array.Empty<int>() : b[7].Ints,
            };
        }
        Templates = root[1];
        PsyTemplate = root[2];
        Ath = root[3].Floats;
        ToneMasks = root[4].Floats;
        _windows = root[5].Ints;
    }

    /// <summary>The rising half of the window of <paramref name="blockSize"/> samples (64 to 8192), as libvorbis has it: the specification's formula, but for the last digits of some values.</summary>
    public float[] Window(int blockSize)
    {
        int half = blockSize / 2, first = half - 32;                                         // the tables before it have 32 + 64 + ... values
        var w = new float[half];
        for (int i = 0; i < half; i++)
        {
            double s = Math.Sin((i + .5) / half * (Math.PI / 2));
            w[i] = (float)Math.Sin(s * s * (Math.PI / 2));
        }
        for (int i = 0; i < _windows.Length; i += 2)
        {
            int k = _windows[i] - first;
            if (k >= 0 && k < half) w[k] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(w[k]) + _windows[i + 1]);
        }
        return w;
    }
}

/// <summary>The fields of a setup template (ve_setup_data_template), in order.</summary>
internal enum VorbisTemplateField
{
    Mappings, RateMapping, QualityMapping, CouplingRestriction, MinSampleRate, MaxSampleRate, BlockSizeShort, BlockSizeLong, ToneMasterAtt, Tone0dB, ToneSuppress, ToneAdjImpulse, ToneAdjLong,
    ToneAdjOther, NoiseGuards, NoiseBiasImpulse, NoiseBiasPadding, NoiseBiasTransition, NoiseBiasLong, NoiseSuppress, NoiseCompand, NoiseCompandShortMapping, NoiseCompandLongMapping,
    NoiseNormalStart, NoiseNormalPartition, NoiseNormalThreshold, AthFloat, AthAbs, Lowpass, GlobalParams, GlobalMapping, StereoModes, FloorBooks, FloorParams, FloorMappings, FloorMappingList, Maps,
}
