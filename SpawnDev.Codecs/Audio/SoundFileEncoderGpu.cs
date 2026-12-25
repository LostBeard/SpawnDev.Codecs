// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Sound files: WAV, Wave64, AIFF, AU and CAF with integers of 8 to 32 bits, floats of 32 and 64, A-law and mu-law, and with ADPCM (AdpcmEncoderGpu). The accelerator makes the bytes, the host writes the header in
// front of them (PcmFileWriter). AudioLoaderGpu reads all of it.
//
// Integers are the nearest to the sample, ties to the even one, with full scale 2^(bits - 1); what is over it becomes the largest or smallest. G.711 is quantized by the decision levels of ITU-T G.711,
// which are not halfway between its values where the step doubles.

using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Container;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Audio;

/// <summary>Kinds of files that <see cref="SoundFileEncoderGpu"/> writes.</summary>
public enum SoundFileKind
{
    /// <summary>WAV: up to 4 GB.</summary>
    Wav,
    /// <summary>Sony's Wave64 (.w64).</summary>
    Wave64,
    /// <summary>AIFF, or AIFC for what AIFF cannot say (.aiff, .aifc): up to 4 GB.</summary>
    Aiff,
    /// <summary>Sun's and NeXT's (.au, .snd).</summary>
    Au,
    /// <summary>Apple's Core Audio Format (.caf).</summary>
    Caf,
}

/// <summary>How a file stores a sample.</summary>
public enum SoundFileSamples
{
    /// <summary>8 bits; unsigned in WAV and Wave64, signed in the others.</summary>
    Int8,
    /// <summary>16 bits.</summary>
    Int16,
    /// <summary>24 bits.</summary>
    Int24,
    /// <summary>32 bits.</summary>
    Int32,
    /// <summary>32-bit floating point: the samples as they are.</summary>
    Float32,
    /// <summary>64-bit floating point.</summary>
    Float64,
    /// <summary>ITU-T G.711's A-law, 8 bits.</summary>
    ALaw,
    /// <summary>ITU-T G.711's mu-law, 8 bits.</summary>
    MuLaw,
    /// <summary>Microsoft's ADPCM: 4 bits a sample, in blocks. WAV and Wave64, one or two channels.</summary>
    AdpcmMicrosoft,
    /// <summary>IMA's ADPCM, 4 bits a sample: in blocks in WAV and Wave64 (one or two channels), in Apple's packets of 64 samples in AIFC and CAF ("ima4").</summary>
    AdpcmIma,
    /// <summary>IMA's ADPCM, 3 bits a sample, in blocks. WAV and Wave64, one or two channels.</summary>
    AdpcmIma3,
}

/// <summary>What <see cref="SoundFileEncoderGpu"/> writes.</summary>
public sealed record SoundFileOptions
{
    /// <summary>The kind of file. Default WAV.</summary>
    public SoundFileKind Kind { get; init; }

    /// <summary>How a sample is stored. Default 16 bits.</summary>
    public SoundFileSamples Samples { get; init; } = SoundFileSamples.Int16;

    /// <summary>Add triangular noise of up to one step before rounding to 8, 16 or 24 bits: quiet sound then ends in an even hiss instead of distortion. Each sample's noise depends on its place alone. Default false.</summary>
    public bool Dither { get; init; }

    /// <summary>The speakers, by the bits of a WAVE file (1 front left, 2 front right, 4 front center, 8 low frequency ...), in WAV, Wave64, AIFF and CAF. null: the usual ones for so many channels. 0: none named.</summary>
    public uint? ChannelMask { get; init; }

    /// <summary>
    /// The order of a sample's bytes, true for the most significant first. null: the usual one, which is that in AIFF and AU, the other in WAV, Wave64 and CAF. WAV has both (RIFX, which few programs read),
    /// CAF too, AIFF the other one for 16 bits only.
    /// </summary>
    public bool? BigEndian { get; init; }

    /// <summary>
    /// ADPCM in WAV and Wave64: the bytes of a block with all its channels, 32 to 8192. A block plays by itself; smaller ones have more headers. null: 256 a channel up to 11025 Hz, and in proportion
    /// above (1024 at 44100 Hz).
    /// </summary>
    public int? AdpcmBlockBytes { get; init; }

    /// <summary>ADPCM: how many ways through the codes the search follows, 1 to 16. Every doubling is worth 0.2 to 0.5 dB and takes about twice as long; the size is the same. Default 8.</summary>
    public int AdpcmSearch { get; init; } = 8;
}

/// <summary>Writes WAV, Wave64, AIFF, AU and CAF files from interleaved float samples. Keep one per accelerator: it holds the kernel that it built.</summary>
public sealed class SoundFileEncoderGpu
{
    // samples a launch: a multiple of the four that a thread has
    private const int Chunk = 1 << 20;

    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<float>, ArrayView<byte>, PcmSampleFormat, int, int, uint>? _toBytes;
    private AdpcmEncoderGpu? _adpcm;

    /// <summary>Compiles nothing: the first file builds the kernel, or <see cref="WarmUpAsync"/>.</summary>
    public SoundFileEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _acc = accelerator;
    }

    /// <summary>ADPCM: samples a round looks at.</summary>
    internal int AdpcmRound { get; set; } = 1 << 21;

    /// <summary>Builds the kernels for files with <paramref name="samples"/>: one for all that is no ADPCM.</summary>
    public async Task WarmUpAsync(SoundFileSamples samples = SoundFileSamples.Int16)
    {
        if (samples is SoundFileSamples.AdpcmMicrosoft or SoundFileSamples.AdpcmIma or SoundFileSamples.AdpcmIma3) await (_adpcm ??= new(_acc)).EnsureAsync();
        else await EnsureAsync();
    }

    private async Task EnsureAsync() => _toBytes ??= await KernelLoadBatch.RunAsync(_acc,
        () => _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<byte>, PcmSampleFormat, int, int, uint>(ToBytesKernel));

    /// <summary>Writes the file of interleaved samples (full scale +-1) that are on the host.</summary>
    public Task<byte[]> EncodeAsync(ReadOnlyMemory<float> samples, int channels, int sampleRate, SoundFileOptions? options = null) =>
        EncodeAsync(samples.Length, channels, sampleRate, options, (to, first, count) => to.CopyFromCPU(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(samples.Span[first..]), count));

    /// <summary>Writes the file of interleaved samples that JavaScript holds, without a copy in .NET.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<byte[]> EncodeAsync(Float32Array samples, int channels, int sampleRate, SoundFileOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(samples);
        return await EncodeAsync(checked((int)samples.Length), channels, sampleRate, options, (to, first, count) =>
        {
            using var part = samples.SubArray(first, first + count);
            DeviceTransfer.Upload(to, part);
        });
    }

    /// <summary>Writes the file of interleaved samples that are on the accelerator.</summary>
    public async Task<byte[]> EncodeAsync(ArrayView<float> samples, int channels, int sampleRate, SoundFileOptions? options = null) =>
        await EncodeAsync(checked((int)samples.Length), channels, sampleRate, options, null, samples);

    private async Task<byte[]> EncodeAsync(int count, int channels, int sampleRate, SoundFileOptions? options, Action<ArrayView1D<float, Stride1D.Dense>, int, int>? upload, ArrayView<float> onDevice = default)
    {
        var o = options ?? new SoundFileOptions();
        bool adpcm = o.Samples is SoundFileSamples.AdpcmMicrosoft or SoundFileSamples.AdpcmIma or SoundFileSamples.AdpcmIma3;
        var format = adpcm ? default : Format(o);
        if (channels is < 1 or > 65535) throw new ArgumentOutOfRangeException(nameof(channels), "A sound has 1 to 65535 channels.");
        if (sampleRate < 1) throw new ArgumentOutOfRangeException(nameof(sampleRate), "A sound has a rate.");
        if (count % channels != 0) throw new ArgumentException($"{count} samples are not a whole number for {channels} channels.");
        if (adpcm) return await AdpcmAsync(count / channels, channels, sampleRate, o, upload, onDevice);
        long data = (long)count * format.Bytes;
        byte[] header = PcmFileWriter.Header(o.Kind, format, data, sampleRate, channels, o.ChannelMask ?? PcmFileWriter.DefaultMask(channels));
        long size = header.Length + data + PcmFileWriter.Padding(o.Kind, data);
        if (size > System.Array.MaxLength) throw new NotSupportedException($"A file of {size} bytes does not fit an array.");
        var file = new byte[size];
        header.CopyTo(file, 0);
        if (count == 0) return file;
        await EnsureAsync();

        int most = Math.Min(Chunk, count + 3 & ~3);
        using var part = _acc.Allocate1D<float>(upload != null ? most : 1);
        using var bytes = _acc.Allocate1D<byte>((long)most * format.Bytes);
        for (int first = 0; first < count; first += Chunk)
        {
            int n = Math.Min(Chunk, count - first);
            upload?.Invoke(part.View.SubView(0, n), first, n);
            _toBytes!(n + 3 >> 2, upload != null ? part.View.SubView(0, n) : onDevice.SubView(first, n), bytes.View, format, n, o.Dither && format.Bytes < 4 ? 1 : 0, (uint)first);
            (await DeviceTransfer.DownloadAsync(bytes.View, (long)n * format.Bytes)).CopyTo(file, header.Length + (long)first * format.Bytes);
        }
        return file;
    }

    private async Task<byte[]> AdpcmAsync(int frames, int channels, int sampleRate, SoundFileOptions o, Action<ArrayView1D<float, Stride1D.Dense>, int, int>? upload, ArrayView<float> onDevice)
    {
        var layout = AdpcmBlocks(o, channels, sampleRate);
        long data = AdpcmEncoderGpu.Blocks(layout, channels, frames) * layout.BlockBytes;
        byte[] header = PcmFileWriter.Header(o.Kind, layout, data, frames, sampleRate, channels, o.ChannelMask ?? PcmFileWriter.DefaultMask(channels));
        long size = header.Length + data + PcmFileWriter.Padding(o.Kind, data);
        if (size > System.Array.MaxLength) throw new NotSupportedException($"A file of {size} bytes does not fit an array.");
        var file = new byte[size];
        header.CopyTo(file, 0);
        if (frames > 0) await (_adpcm ??= new(_acc)).EncodeAsync(frames, channels, layout, o.AdpcmSearch, AdpcmRound, upload, onDevice, file, header.Length);
        return file;
    }

    /// <summary>The blocks of ADPCM that <paramref name="o"/> asks for; throws for what the kind of file does not have.</summary>
    private static AdpcmLayout AdpcmBlocks(SoundFileOptions o, int channels, int rate)
    {
        if (!Enum.IsDefined(o.Kind)) throw new ArgumentOutOfRangeException(nameof(o), "No such kind of file.");
        if (o.AdpcmSearch is < 1 or > AdpcmEncoderGpu.MostWays) throw new ArgumentOutOfRangeException(nameof(o), $"The search follows 1 to {AdpcmEncoderGpu.MostWays} ways, not {o.AdpcmSearch}.");
        bool wave = o.Kind is SoundFileKind.Wav or SoundFileKind.Wave64, big = o.Kind is SoundFileKind.Aiff or SoundFileKind.Au;
        if (o.Kind == SoundFileKind.Au || !wave && o.Samples != SoundFileSamples.AdpcmIma) throw new NotSupportedException($"{o.Kind} files do not have {o.Samples}.");
        if (o.BigEndian is { } order && order != big) throw new NotSupportedException($"{o.Kind} files have {o.Samples} in one order of bytes only.");
        if (!wave) return new AdpcmLayout(AdpcmKind.ImaApple, 4, 34 * channels, []);
        if (channels > 2) throw new NotSupportedException($"{o.Kind} files have {o.Samples} with one or two channels, not {channels}.");
        int most = 8192, bytes = o.AdpcmBlockBytes ?? (int)Math.Clamp(256L * channels * Math.Max(1, rate / 11025), 256, most);
        if (bytes is < 32 or > 8192) throw new ArgumentOutOfRangeException(nameof(o), $"A block of ADPCM has 32 to {most} bytes, not {bytes}.");
        if (o.Samples == SoundFileSamples.AdpcmMicrosoft) return new AdpcmLayout(AdpcmKind.Microsoft, 4, bytes, AdpcmEncoderGpu.Coefficients);
        // IMA's codes come in groups of 8 (4 bits) or 32 (3 bits) for each channel in turn
        int bits = o.Samples == SoundFileSamples.AdpcmIma3 ? 3 : 4, turn = (bits == 3 ? 12 : 4) * channels, codes = bytes - 4 * channels;
        if (codes % turn != 0)
        {
            if (o.AdpcmBlockBytes != null) throw new ArgumentOutOfRangeException(nameof(o), $"A block of {o.Samples} for {channels} channels has {4 * channels} bytes and a multiple of {turn}, not {bytes}.");
            bytes -= codes % turn;
        }
        return new AdpcmLayout(AdpcmKind.Ima, bits, bytes, []);
    }

    /// <summary>The samples' form in the file that <paramref name="o"/> asks for; throws for one that the kind of file does not have.</summary>
    private static PcmSampleFormat Format(SoundFileOptions o)
    {
        if (!Enum.IsDefined(o.Kind)) throw new ArgumentOutOfRangeException(nameof(o), "No such kind of file.");
        bool wave = o.Kind is SoundFileKind.Wav or SoundFileKind.Wave64, big = o.BigEndian ?? o.Kind is SoundFileKind.Aiff or SoundFileKind.Au;
        var format = o.Samples switch
        {
            SoundFileSamples.Int8 => new PcmSampleFormat { Bytes = 1, SignedByte = wave ? 0 : 1 },
            SoundFileSamples.Int16 => new PcmSampleFormat { Bytes = 2 },
            SoundFileSamples.Int24 => new PcmSampleFormat { Bytes = 3 },
            SoundFileSamples.Int32 => new PcmSampleFormat { Bytes = 4 },
            SoundFileSamples.Float32 => new PcmSampleFormat { Bytes = 4, IsFloat = 1 },
            SoundFileSamples.Float64 => new PcmSampleFormat { Bytes = 8, IsFloat = 1 },
            SoundFileSamples.ALaw => new PcmSampleFormat { Bytes = 1, Law = 1 },
            SoundFileSamples.MuLaw => new PcmSampleFormat { Bytes = 1, Law = 2 },
            _ => throw new ArgumentOutOfRangeException(nameof(o), "No such form of samples."),
        };
        bool either = format.Bytes == 1 || o.Kind is SoundFileKind.Wav or SoundFileKind.Caf || o.Kind == SoundFileKind.Aiff && o.Samples == SoundFileSamples.Int16;
        if (!either && big != (o.Kind is SoundFileKind.Aiff or SoundFileKind.Au)) throw new NotSupportedException($"{o.Kind} files have {o.Samples} in the other order of bytes only.");
        format.BigEndian = big && (format.Bytes > 1 || o.Kind == SoundFileKind.Wav) ? 1 : 0;   // single bytes have no order, but RIFX's header has
        return format;
    }

    /// <summary>
    /// One thread four samples, so that each writes whole words: <paramref name="count"/> samples as <paramref name="format"/> has them. In 32-bit integers and floats, which every backend has.
    /// <paramref name="first"/>: the place of the first one in the file, for the noise of <paramref name="dither"/>.
    /// </summary>
    private static void ToBytesKernel(Index1D i, ArrayView<float> samples, [ExclusiveWordWrites] ArrayView<byte> bytes, PcmSampleFormat format, int count, int dither, uint first)
    {
        for (int k = 0; k < 4; k++)
        {
            int n = 4 * i + k;
            // the stored sample, its most significant byte at the top of 64 bits
            uint high = 0, low = 0;
            if (n < count)
            {
                float x = samples[n];
                if (format.IsFloat != 0)
                {
                    high = Interop.FloatAsInt(x);
                    if (format.Bytes == 8) Widen(high, out high, out low);
                }
                else if (format.Law != 0) high = (uint)(format.Law == 1 ? ALaw(x) : MuLaw(x)) << 24;
                else
                {
                    high = (uint)Integer(x, 8 * format.Bytes, dither != 0 ? Noise(first + (uint)n) : 0f) << (32 - 8 * format.Bytes);
                    if ((format.Bytes == 1) & (format.SignedByte == 0)) high ^= 0x80000000u;
                }
            }
            for (int b = 0; b < format.Bytes; b++)
            {
                int place = format.BigEndian != 0 ? b : format.Bytes - 1 - b;   // from the most significant on
                bytes[n * format.Bytes + b] = (byte)(place < 4 ? high >> (24 - (place << 3)) : low >> (56 - (place << 3)));
            }
        }
    }

    private static bool IsNaN(float x) => (Interop.FloatAsInt(x) & 0x7FFFFFFFu) > 0x7F800000u;

    /// <summary>x &lt; 0 by its bits, for all but no number: cards that take the smallest numbers for zero, as WebGPU allows, answer no for those.</summary>
    private static bool IsBelowZero(float x) => Interop.FloatAsInt(x) - 0x80000001u < 0x7F800000u;

    /// <summary>The integer of <paramref name="bits"/> bits nearest to x at full scale 2^(bits - 1), ties to even; with noise the nearest to their sum. What is no number is 0.</summary>
    internal static int Integer(float x, int bits, float noise)
    {
        float full = Interop.IntAsFloat((uint)(126 + bits) << 23), v = x * full;   // exact, being a power of two
        int most = int.MaxValue >> (32 - bits);
        int result;
        if (IsNaN(x)) result = 0;
        else if (v >= full) result = most;
        else if (v < -full) result = -most - 1;
        else
        {
            float whole = XMath.Floor(v), rest = v - whole;   // exact
            int down = (int)whole;
            int up = noise != 0f ? (int)XMath.Floor(rest + noise + 0.5f) : ((rest > 0.5f) | ((rest == 0.5f) & ((down & 1) != 0)) ? 1 : 0);
            // 32 bits have no fraction near their limits, and no noise, so there the sum stays in them
            result = bits == 32 ? down + up : XMath.Clamp(down + up, -most - 1, most);
        }
        return result;
    }

    /// <summary>The noise of the sample at <paramref name="n"/>, in steps: the difference of two even ones, over (-1, 1). A mix of its place's bits (as PCG's output function does).</summary>
    private static float Noise(uint n)
    {
        uint state = n * 747796405u + 2891336453u;
        uint word = ((state >> (int)((state >> 28) + 4)) ^ state) * 277803737u;
        word = (word >> 22) ^ word;
        return ((int)(word >> 16) - (int)(word & 0xFFFF)) * (1f / 65536f);
    }

    /// <summary>A 32-bit float's bits as those of a 64-bit one with the same value.</summary>
    private static void Widen(uint bits, out uint high, out uint low)
    {
        uint sign = bits & 0x80000000u, mantissa = bits & 0x7FFFFFu;
        int exponent = (int)(bits >> 23 & 0xFF);
        if (exponent == 255) exponent = 2047;              // infinite, or no number
        else if (exponent != 0) exponent += 896;           // 1023 - 127
        else if (mantissa != 0)
        {
            // below 2^-126 the first bit is not implied: bring it to its place
            exponent = 897;
            for (int k = 0; k < 23; k++)
            {
                if ((mantissa & 0x800000u) == 0)
                {
                    mantissa <<= 1;
                    exponent--;
                }
            }
            mantissa &= 0x7FFFFFu;
        }
        high = sign | (uint)exponent << 20 | mantissa >> 3;
        low = mantissa << 29;
    }

    /// <summary>The sample's size in steps of 2^-<paramref name="bits"/>, rounded down, up to full scale.</summary>
    private static int Size(float x, int bits)
    {
        float size = XMath.Abs(x);
        return IsNaN(x) ? 0 : (int)XMath.Floor(XMath.Min(size, 1f) * (1 << bits));
    }

    /// <summary>ITU-T G.711, A-law: 13 bits with the sign, the decision levels of its table 1a.</summary>
    private static int ALaw(float x)
    {
        int size = XMath.Min(Size(x, 12) >> 1, 2047), segment = 0;
        for (int k = 0; k < 7; k++)
        {
            if (size >= 32) { size >>= 1; segment++; }
        }
        // the first two segments have the same step
        int code = size >= 16 ? (segment + 1 << 4) + size - 16 : size;
        return (IsBelowZero(x) ? code : code | 0x80) ^ 0x55;
    }

    /// <summary>ITU-T G.711, mu-law: 14 bits with the sign, the decision levels of its table 2a.</summary>
    private static int MuLaw(float x)
    {
        int size = XMath.Min(Size(x, 13) + 33, 0x1FFF), segment = 0;
        for (int k = 0; k < 7; k++)
        {
            if (size >= 64) { size >>= 1; segment++; }
        }
        return ((7 - segment) << 4 | 15 - (size - 32 >> 1)) | (IsBelowZero(x) ? 0 : 0x80);
    }
}
