// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Ogg Vorbis encoding: PCM -> Vorbis packets (VorbisEncoderGpu, on the accelerator) -> an Ogg Vorbis file (OggVorbisWriter). The host uploads the input once and frames the packets.

using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>An encoded Vorbis stream for a container: the three header packets and the packets of sound.</summary>
public sealed record VorbisPacketStream(byte[] IdentificationHeader, byte[] CommentHeader, byte[] SetupHeader, int SampleRate, int Channels, IReadOnlyList<EncodedVorbisPacket> Packets);

/// <summary>
/// Encodes PCM to an Ogg Vorbis file with <see cref="VorbisEncoderGpu"/> and <see cref="OggVorbisWriter"/>. Input is interleaved PCM of 8 to 200 kHz, 1 to 255 channels: float (full scale -1 to 1) or
/// int16, each as managed memory, as a JS typed array (browser accelerators) or as a view on the accelerator. More than two channels come in the order of a WAVE file (5.1: front left and right,
/// centre, low frequencies, rear left and right) unless <paramref name="waveOrder"/> is off, which means Vorbis's own order.
/// </summary>
public static class OggVorbisEncoder
{
    // samples of all channels that go through the channel order at a time
    private const int OrderChunk = 1 << 20;

    // ---- float ----

    /// <summary>Encodes interleaved float PCM; returns the Ogg Vorbis file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ReadOnlyMemory<float> pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var d = accelerator.Allocate1D<float>(Math.Max(1, pcm.Length));
        Upload(d.View, pcm.Span);
        return await EncodeAsync(accelerator, d.View.SubView(0, pcm.Length), sampleRate, channels, options, waveOrder);
    }

    /// <summary>Encodes interleaved float PCM held in a JS <see cref="Float32Array"/> (browser accelerators); the samples go from JS to the GPU without entering the .NET heap.</summary>
    [SupportedOSPlatform("browser")]
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, Float32Array pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(pcm);
        long n = (long)pcm.ByteLength / sizeof(float);
        using var d = accelerator.Allocate1D<float>(Math.Max(1, n));
        if (n > 0) DeviceTransfer.Upload(d.View.SubView(0, n), (TypedArray)pcm);
        return await EncodeAsync(accelerator, d.View.SubView(0, n), sampleRate, channels, options, waveOrder);
    }

    /// <summary>Encodes interleaved float PCM already on the accelerator; returns the Ogg Vorbis file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        using var file = new MemoryStream();
        await EncodeAsync(accelerator, pcm, sampleRate, channels, file, options, waveOrder);
        return file.ToArray();
    }

    /// <summary>Encodes interleaved float PCM already on the accelerator into <paramref name="output"/> (left open). Every other overload comes here.</summary>
    public static async Task EncodeAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels, Stream output, VorbisEncodeOptions? options = null,
        bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(output);
        options ??= new VorbisEncodeOptions();
        OggVorbisWriter? writer = null;
        try
        {
            await EncodeCoreAsync(accelerator, pcm, sampleRate, channels, options, waveOrder,
                encoder => writer = new OggVorbisWriter(output, encoder.IdentificationHeader, encoder.CommentHeader, encoder.SetupHeader, options.Serial, options.PageDurationUs, leaveOpen: true),
                packet => writer!.WritePacket(packet.Data, packet.GranulePosition));
            writer!.Finish();
        }
        finally { writer?.Dispose(); }
    }

    // ---- int16 ----

    /// <summary>Encodes interleaved int16 PCM; returns the Ogg Vorbis file.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ReadOnlyMemory<short> pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var d = accelerator.Allocate1D<short>(Math.Max(1, pcm.Length));
        Upload(d.View, pcm.Span);
        return await EncodeAsync(accelerator, d.View.SubView(0, pcm.Length), sampleRate, channels, options, waveOrder);
    }

    /// <summary>Encodes interleaved int16 PCM held in a JS <see cref="Int16Array"/> (browser accelerators); the samples go from JS to the GPU without entering the .NET heap.</summary>
    [SupportedOSPlatform("browser")]
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, Int16Array pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(pcm);
        long n = (long)pcm.ByteLength / sizeof(short);
        using var d = accelerator.Allocate1D<short>(Math.Max(1, n));
        if (n > 0) DeviceTransfer.Upload(d.View.SubView(0, n), (TypedArray)pcm);
        return await EncodeAsync(accelerator, d.View.SubView(0, n), sampleRate, channels, options, waveOrder);
    }

    /// <summary>Encodes interleaved int16 PCM already on the accelerator; returns the Ogg Vorbis file. The samples become floats there, as 1/32768 of themselves.</summary>
    public static async Task<byte[]> EncodeAsync(Accelerator accelerator, ArrayView1D<short, Stride1D.Dense> pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null, bool waveOrder = true)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var floats = accelerator.Allocate1D<float>(Math.Max(1, pcm.Length));
        if (pcm.Length > 0)
        {
            var convert = KernelLoadBatch.Keep(accelerator, "OggVorbisEncoder.ToFloat", await KernelLoadBatch.RunAsync(accelerator,
                () => accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<float>>(ToFloatKernel)));
            var pacer = new LaunchPacer(accelerator);
            for (long at = 0; at < pcm.Length; at += OrderChunk)
            {
                int count = (int)Math.Min(OrderChunk, pcm.Length - at);
                convert(count, pcm.SubView(at, count), floats.View.SubView(at, count));
                await pacer.LaunchedAsync();
            }
        }
        return await EncodeAsync(accelerator, floats.View.SubView(0, pcm.Length), sampleRate, channels, options, waveOrder);
    }

    private static void ToFloatKernel(Index1D i, ArrayView<short> samples, ArrayView<float> floats) => floats[i] = samples[i] * (1f / 32768f);

    // ---- packets ----

    /// <summary>Encodes interleaved float PCM already on the accelerator to the headers and packets that a container needs (WebM, Matroska).</summary>
    public static async Task<VorbisPacketStream> EncodePacketsAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels, VorbisEncodeOptions? options = null,
        bool waveOrder = true)
    {
        byte[] identification = null!, comment = null!, setup = null!;
        var packets = new List<EncodedVorbisPacket>();
        await EncodeCoreAsync(accelerator, pcm, sampleRate, channels, options, waveOrder,
            encoder => (identification, comment, setup) = (encoder.IdentificationHeader, encoder.CommentHeader, encoder.SetupHeader), packets.Add);
        return new VorbisPacketStream(identification, comment, setup, sampleRate, channels, packets);
    }

    private static async Task EncodeCoreAsync(Accelerator accelerator, ArrayView1D<float, Stride1D.Dense> pcm, int sampleRate, int channels, VorbisEncodeOptions? options, bool waveOrder,
        Action<VorbisEncoderGpu> begin, Action<EncodedVorbisPacket> packet)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (channels is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channels), "Vorbis has 1 to 255 channels.");
        if (pcm.Length % channels != 0) throw new ArgumentException("The sample count is not a multiple of the channel count.", nameof(pcm));
        using var encoder = new VorbisEncoderGpu(accelerator, sampleRate, channels, options);
        begin(encoder);
        if (!waveOrder || channels is < 3 or 4 or > 8)
        {
            await encoder.RunAsync(pcm, true, packet);
            return;
        }

        // the order of the channels first
        var order = KernelLoadBatch.Keep(accelerator, "OggVorbisEncoder.Order", await KernelLoadBatch.RunAsync(accelerator,
            () => accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, int>(OrderKernel)));
        // which channel of a WAVE file each channel of Vorbis is
        var wave = new int[channels];
        for (int c = 0; c < channels; c++) wave[SpawnDev.Codecs.Video.SoundLoaderGpu.VorbisOrder(channels) >> 4 * c & 15] = c;
        using var from = accelerator.Allocate1D(wave);
        int chunk = OrderChunk / channels * channels;
        using var ordered = accelerator.Allocate1D<float>(Math.Max(1, Math.Min(chunk, pcm.Length)));
        for (long at = 0; ; at += chunk)
        {
            int count = (int)Math.Min(chunk, pcm.Length - at);
            if (count > 0) order(count, pcm.SubView(at, count), ordered.View, from.View, channels);
            bool last = at + chunk >= pcm.Length;
            await encoder.RunAsync(ordered.View.SubView(0, count), last, packet);
            if (last) return;
        }
    }

    private static void OrderKernel(Index1D i, ArrayView<float> samples, ArrayView<float> ordered, ArrayView<int> from, int channels)
    {
        int n = i, frame = n / channels;
        ordered[n] = samples[frame * channels + from[n - frame * channels]];
    }

    /// <summary>Compiles and loads every kernel the encode uses (<see cref="VorbisEncoderGpu.WarmUpAsync"/>), for float and int16 input. In a browser the first time can take long: call this early.</summary>
    public static async Task WarmUpAsync(Accelerator accelerator, int channels = 2, VorbisEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        await EncodeAsync(accelerator, new short[5000 * channels], 44100, channels, options);
    }

    private static void Upload<T>(ArrayView1D<T, Stride1D.Dense> dest, ReadOnlySpan<T> src) where T : unmanaged
    {
        if (src.Length == 0) return;
        dest.SubView(0, src.Length).CopyFromCPU(ref MemoryMarshal.GetReference(src), src.Length);
    }
}
