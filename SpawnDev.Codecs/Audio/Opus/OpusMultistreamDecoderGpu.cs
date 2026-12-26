// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Opus with any number of channels (RFC 7845 section 5.1.1; libopus 1.5.2 opus_multistream_decode): a packet holds one Opus packet for each of several streams, all but the
// last in the self-delimited framing of RFC 6716 appendix B. The first streams are coupled (stereo), the others mono, and a mapping says which decoded channel each channel of
// the output is. Every stream has a decoder of its own (OpusDecoderGpu); one small launch a stream puts its samples where the mapping wants them. Ambisonics can have a matrix in
// place of the mapping (RFC 8486 section 3.2; libopus opus_projection_decode): then the launch adds the stream's share to every output channel.
//
// Upstream: libopus src/opus_multistream_decoder.c, src/opus_multistream.c (validate_layout), src/opus_projection_decoder.c, src/mapping_matrix.c. BSD 3-Clause, NOTICE.md.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>
/// Decoder for Opus streams of more than one Opus stream: surround sound (channel mapping family 1), ambisonics (2, and 3 by <see cref="CreateProjection"/>) and separate channels (255). One instance per sound (it keeps
/// the state between packets on the accelerator). Output is interleaved float PCM in the order of the channel mapping, equal to a fixed-point libopus 1.5.2's
/// opus_multistream_decode / 32768.
/// </summary>
public sealed class OpusMultistreamDecoderGpu : IDisposable
{
    /// <summary>The value of a channel mapping for a channel that stays silent.</summary>
    public const byte SilentChannel = 255;

    private readonly Accelerator _accelerator;
    private readonly OpusDecoderGpu[] _streams;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _table;   // the channel mapping, or the matrix
    private readonly bool _matrix;
    private readonly StageBuffer<byte> _packet;
    private readonly StageBuffer<float> _pcm;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<float>, int, int, int, int, float>? _placeKernel;
    private Task? _kernelsLoad;

    /// <summary>
    /// A decoder of <paramref name="channelCount"/> channels at <paramref name="sampleRateHz"/> (8000, 12000, 16000, 24000 or 48000). The other three are an OpusHead's
    /// (RFC 7845): the streams in a packet, how many of them, the first ones, are stereo, and for each output channel the decoded one it is: 2 s and 2 s + 1 of the stereo
    /// stream s, then one of each mono stream, or <see cref="SilentChannel"/>.
    /// </summary>
    public OpusMultistreamDecoderGpu(Accelerator accelerator, int sampleRateHz, int channelCount, int streamCount, int coupledCount, ReadOnlySpan<byte> mapping)
        : this(accelerator, sampleRateHz, channelCount, streamCount, coupledCount, Table(channelCount, streamCount, coupledCount, mapping), false)
    {
    }

    /// <summary>
    /// A decoder for ambisonics with a matrix (channel mapping family 3, RFC 8486 section 3.2; libopus opus_projection_decoder_create): every output channel is a sum of all the
    /// decoded ones. <paramref name="demixingMatrix"/> has a column of <paramref name="channelCount"/> factors (1.0 = 32768) for each decoded channel, two of each stereo stream and
    /// one of each mono stream: the numbers that follow the stream counts in the OpusHead. The samples are those of opus_projection_decode / 32768, but past full scale they go on
    /// where its int16 ones wrap around.
    /// </summary>
    public static OpusMultistreamDecoderGpu CreateProjection(Accelerator accelerator, int sampleRateHz, int channelCount, int streamCount, int coupledCount, ReadOnlySpan<short> demixingMatrix)
    {
        if (!IsLayout(0, streamCount, coupledCount, default) || demixingMatrix.Length != channelCount * (streamCount + coupledCount))
            throw new ArgumentException($"A matrix of {demixingMatrix.Length} factors for {channelCount} channels of {streamCount} streams, {coupledCount} of them stereo.", nameof(demixingMatrix));
        return new OpusMultistreamDecoderGpu(accelerator, sampleRateHz, channelCount, streamCount, coupledCount, demixingMatrix.ToArray().Select(m => (int)m).ToArray(), true);
    }

    private static int[] Table(int channelCount, int streamCount, int coupledCount, ReadOnlySpan<byte> mapping)
    {
        if (channelCount is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channelCount));
        if (!IsLayout(channelCount, streamCount, coupledCount, mapping))
            throw new ArgumentException($"{channelCount} channels of {streamCount} streams, {coupledCount} of them stereo, with this mapping are not an Opus channel layout.", nameof(mapping));
        return mapping[..channelCount].ToArray().Select(m => (int)m).ToArray();
    }

    private OpusMultistreamDecoderGpu(Accelerator accelerator, int sampleRateHz, int channelCount, int streamCount, int coupledCount, int[] table, bool matrix)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (channelCount is < 1 or > 255) throw new ArgumentOutOfRangeException(nameof(channelCount));
        _accelerator = accelerator;
        _matrix = matrix;
        SampleRateHz = sampleRateHz;
        ChannelCount = channelCount;
        CoupledCount = coupledCount;
        _streams = new OpusDecoderGpu[streamCount];
        for (int s = 0; s < streamCount; s++) _streams[s] = new OpusDecoderGpu(accelerator, sampleRateHz, s < coupledCount ? 2 : 1);
        _table = accelerator.Allocate1D(table);
        _packet = new StageBuffer<byte>(accelerator);
        _pcm = new StageBuffer<float>(accelerator);
    }

    /// <summary>Whether libopus takes the layout: at most 255 decoded channels, and every channel of the output one of them or silent.</summary>
    internal static bool IsLayout(int channels, int streams, int coupled, ReadOnlySpan<byte> mapping)
    {
        if (streams < 1 || coupled < 0 || coupled > streams || streams > 255 - coupled || mapping.Length < channels) return false;
        foreach (byte m in mapping[..channels])
            if (m >= streams + coupled && m != SilentChannel) return false;
        return true;
    }

    /// <summary>Output sample rate in Hz.</summary>
    public int SampleRateHz { get; }

    /// <summary>Output channels.</summary>
    public int ChannelCount { get; }

    /// <summary>Opus streams in a packet.</summary>
    public int StreamCount => _streams.Length;

    /// <summary>The first streams, which are stereo.</summary>
    public int CoupledCount { get; }

    /// <summary>Most floats one packet can produce.</summary>
    public int MaxSamplesPerPacket => OpusDecoderGpu.MaxSamplesPerChannel * ChannelCount;

    /// <summary>The gain of every stream (<see cref="OpusDecoderGpu.OutputGainQ8"/>).</summary>
    public int OutputGainQ8
    {
        get => _streams[0].OutputGainQ8;
        set { foreach (var s in _streams) s.OutputGainQ8 = value; }
    }

    /// <summary>Whether every stream leaves the phase inversion of its bands out (<see cref="OpusDecoderGpu.PhaseInversionDisabled"/>). Unless it is set, only the mono streams do; it
    /// reads as the first stream's.</summary>
    public bool PhaseInversionDisabled
    {
        get => _streams[0].PhaseInversionDisabled;
        set { foreach (var s in _streams) s.PhaseInversionDisabled = value; }
    }

    /// <summary>Samples per channel of the last packet decoded or concealed, 0 before the first one.</summary>
    public int LastPacketSamples => _streams[0].LastPacketSamples;

    /// <summary>Forget the sound (<see cref="OpusDecoderGpu.Reset"/>): the next packet decodes as the first one of a new decoder does.</summary>
    public void Reset()
    {
        foreach (var s in _streams) s.Reset();
    }

    /// <summary>What an int16 sample is multiplied with for the output: 1 / 32768, times a gain that may go past full scale (<see cref="OutputGainQ8"/> is libopus's, which clips).</summary>
    internal float Scale { get; set; } = 1f / 32768f;

    private async Task LoadKernelsAsync()
        => _placeKernel = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<float>, int, int, int, int, float>(_matrix ? MixKernel : PlaceKernel);

    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    /// <summary>Compile and load every kernel ahead of the first packet (<see cref="OpusDecoderGpu.WarmUpAsync"/>). The streams share theirs: the first one builds them.</summary>
    public async Task WarmUpAsync()
    {
        await KernelLoadBatch.TogetherAsync(_accelerator, EnsureKernelsAsync, _streams[0].WarmUpAsync);
        for (int s = 1; s < _streams.Length; s++) await _streams[s].WarmUpAsync();
    }

    /// <summary>Decode one packet. Returns the interleaved float PCM. A terminal CPU sink; in a browser prefer the TypedArray overload.</summary>
    public async Task<float[]> DecodePacketAsync(ReadOnlyMemory<byte> packet)
    {
        var bytes = packet.ToArray();
        var device = _packet.Ensure(bytes.Length);
        DeviceTransfer.Upload(device, bytes);
        var pcm = _pcm.Ensure(MaxSamplesPerPacket);
        int samples = await DecodePacketAsync(bytes, 0, bytes.Length, device, pcm, 0);
        return await pcm.SubView(0, (long)samples * ChannelCount).CopyToHostAsync();
    }

    /// <summary>
    /// Decode one packet that is already on the accelerator into a caller-owned view (at least <see cref="MaxSamplesPerPacket"/> floats), interleaved. Returns the samples per
    /// channel written. The packet's bytes cross to the host: the sizes of the streams stand between them.
    /// </summary>
    public async Task<int> DecodePacketAsync(ArrayView1D<byte, Stride1D.Dense> packet, int packetLength, ArrayView1D<float, Stride1D.Dense> pcmOut)
    {
        if (packetLength <= 0 || packetLength > packet.Length) throw new ArgumentOutOfRangeException(nameof(packetLength));
        if (pcmOut.Length < MaxSamplesPerPacket) throw new ArgumentException($"pcmOut must hold {MaxSamplesPerPacket} floats (MaxSamplesPerPacket).", nameof(pcmOut));
        var bytes = await packet.SubView(0, packetLength).CopyToHostAsync();
        return await DecodePacketAsync(bytes, 0, packetLength, packet, pcmOut, 0);
    }

    /// <summary>Decode one packet held in a JS typed array (browser accelerators only); the samples come back as a JS <see cref="Float32Array"/> the caller disposes.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Float32Array> DecodePacketAsync(TypedArray packet)
    {
        ArgumentNullException.ThrowIfNull(packet);
        int length = (int)packet.ByteLength;
        if (length == 0) throw new ArgumentException("Empty Opus packet.", nameof(packet));
        var device = _packet.Ensure(length);
        DeviceTransfer.Upload(device, packet);
        var pcm = _pcm.Ensure(MaxSamplesPerPacket);
        int samples = await DecodePacketAsync(device, length, pcm);
        return await DeviceTransfer.DownloadFloat32ArrayAsync(pcm, (long)samples * ChannelCount);
    }

    /// <summary>
    /// The packet of <paramref name="length"/> bytes from <paramref name="start"/> on in <paramref name="bytes"/>, all of which <paramref name="device"/> has too, into
    /// <paramref name="pcmOut"/> from <paramref name="outAt"/> on. Returns the samples per channel. It may return before the accelerator has done the work.
    /// </summary>
    internal async Task<int> DecodePacketAsync(byte[] bytes, int start, int length, ArrayView1D<byte, Stride1D.Dense> device, ArrayView<float> pcmOut, int outAt)
    {
        var packets = Split(bytes, start, length);
        await EnsureKernelsAsync();
        int samples = 0;
        for (int s = 0; s < _streams.Length; s++)
        {
            samples = await _streams[s].DecodeToPcm16Async(packets[s], bytes, device);
            Place(s, samples, pcmOut, outAt);
        }
        return samples;
    }

    /// <summary>The packet of every stream (libopus opus_multistream_packet_validate: all of the same duration).</summary>
    private OpusPacket[] Split(byte[] bytes, int start, int length)
    {
        int streams = _streams.Length, at = start, end = start + length;
        if (length < 2 * streams - 1) throw new ArgumentException($"Malformed Opus packet: {length} bytes for {streams} streams.");
        var packets = new OpusPacket[streams];
        for (int s = 0; s < streams; s++)
        {
            if (at >= end || !OpusPacketParser.TryParse(new ReadOnlyMemory<byte>(bytes, at, end - at), selfDelimited: s != streams - 1, out var packet, out _) || packet is null)
                throw new ArgumentException($"Malformed Opus packet: stream {s} of {streams}.");
            if (s > 0 && packet.GetTotalSamples(SampleRateHz) != packets[0].GetTotalSamples(SampleRateHz)) throw new ArgumentException($"Malformed Opus packet: stream {s} has another duration.");
            packets[s] = packet;
            at += packet.PacketLength;
        }
        return packets;
    }

    /// <summary>Conceal <paramref name="samplesPerChannel"/> samples (a multiple of 2.5 ms) of a lost packet, each stream as <see cref="OpusDecoderGpu.DecodeLostAsync(int)"/>.</summary>
    public async Task<float[]> DecodeLostAsync(int samplesPerChannel)
    {
        var pcm = _pcm.Ensure(MaxSamplesPerPacket);
        int samples = await DecodeLostAsync(samplesPerChannel, pcm);
        return await pcm.SubView(0, (long)samples * ChannelCount).CopyToHostAsync();
    }

    /// <summary>Conceal a lost packet into a caller-owned view (at least <see cref="MaxSamplesPerPacket"/> floats). Returns the samples per channel written.</summary>
    public async Task<int> DecodeLostAsync(int samplesPerChannel, ArrayView1D<float, Stride1D.Dense> pcmOut)
    {
        if (pcmOut.Length < MaxSamplesPerPacket) throw new ArgumentException($"pcmOut must hold {MaxSamplesPerPacket} floats (MaxSamplesPerPacket).", nameof(pcmOut));
        await EnsureKernelsAsync();
        for (int s = 0; s < _streams.Length; s++) Place(s, await _streams[s].ConcealToPcm16Async(samplesPerChannel), pcmOut, 0);
        return samplesPerChannel;
    }

    /// <summary>
    /// Make the samples of a lost packet with the help of the packet after it, each stream as <see cref="OpusDecoderGpu.DecodeLostAsync(int, ReadOnlyMemory{byte})"/>. libopus
    /// refuses a next packet that lasts longer than <paramref name="samplesPerChannel"/>; here a stream whose frames do is concealed.
    /// </summary>
    public async Task<float[]> DecodeLostAsync(int samplesPerChannel, ReadOnlyMemory<byte> nextPacket)
    {
        var bytes = nextPacket.ToArray();
        var packets = Split(bytes, 0, bytes.Length);
        var device = _packet.Ensure(bytes.Length);
        DeviceTransfer.Upload(device, bytes);
        var pcm = _pcm.Ensure(MaxSamplesPerPacket);
        await RecoverAsync(samplesPerChannel, packets, bytes, device, pcm);
        return await pcm.SubView(0, (long)samplesPerChannel * ChannelCount).CopyToHostAsync();
    }

    /// <summary>As <see cref="DecodeLostAsync(int, ReadOnlyMemory{byte})"/>, with the next packet already on the accelerator and the samples into a caller-owned view (at least
    /// <see cref="MaxSamplesPerPacket"/> floats). Returns the samples per channel written.</summary>
    public async Task<int> DecodeLostAsync(int samplesPerChannel, ArrayView1D<byte, Stride1D.Dense> nextPacket, int packetLength, ArrayView1D<float, Stride1D.Dense> pcmOut)
    {
        if (packetLength <= 0 || packetLength > nextPacket.Length) throw new ArgumentOutOfRangeException(nameof(packetLength));
        if (pcmOut.Length < MaxSamplesPerPacket) throw new ArgumentException($"pcmOut must hold {MaxSamplesPerPacket} floats (MaxSamplesPerPacket).", nameof(pcmOut));
        var bytes = await nextPacket.SubView(0, packetLength).CopyToHostAsync();
        await RecoverAsync(samplesPerChannel, Split(bytes, 0, packetLength), bytes, nextPacket, pcmOut);
        return samplesPerChannel;
    }

    /// <summary>As <see cref="DecodeLostAsync(int, ReadOnlyMemory{byte})"/>, with the next packet in a JS typed array (browser accelerators only); the samples come back as a JS
    /// <see cref="Float32Array"/> the caller disposes.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Float32Array> DecodeLostAsync(int samplesPerChannel, TypedArray nextPacket)
    {
        ArgumentNullException.ThrowIfNull(nextPacket);
        int length = (int)nextPacket.ByteLength;
        if (length == 0) throw new ArgumentException("Empty Opus packet.", nameof(nextPacket));
        var device = _packet.Ensure(length);
        DeviceTransfer.Upload(device, nextPacket);
        var pcm = _pcm.Ensure(MaxSamplesPerPacket);
        int samples = await DecodeLostAsync(samplesPerChannel, device, length, pcm);
        return await DeviceTransfer.DownloadFloat32ArrayAsync(pcm, (long)samples * ChannelCount);
    }

    private async Task RecoverAsync(int samplesPerChannel, OpusPacket[] next, byte[] bytes, ArrayView1D<byte, Stride1D.Dense> device, ArrayView<float> pcmOut)
    {
        await EnsureKernelsAsync();
        for (int s = 0; s < _streams.Length; s++) Place(s, await _streams[s].RecoverToPcm16Async(samplesPerChannel, next[s], bytes, device), pcmOut, 0);
    }

    /// <summary>The final ranges of all streams, exclusive-or'ed (libopus OPUS_GET_FINAL_RANGE).</summary>
    public async Task<uint> GetFinalRangeAsync()
    {
        uint range = 0;
        foreach (var s in _streams) range ^= await s.GetFinalRangeAsync();
        return range;
    }

    private void Place(int stream, int samples, ArrayView<float> pcmOut, int outAt)
    {
        bool stereo = stream < CoupledCount;
        int first = stereo ? 2 * stream : stream + CoupledCount;
        float scale = _matrix && stream < _streams.Length - 1 ? 1 : Scale;   // a sum is scaled when it is complete
        _placeKernel!(samples * ChannelCount, _streams[stream].Pcm16, _table.View, pcmOut, ChannelCount, first, stereo ? first + 1 : first, outAt, scale);
    }

    /// <summary>One thread a sample of the output: those whose channel is one of this stream's (<paramref name="first"/>, and <paramref name="last"/> if it is stereo) take it; the first stream also makes the silent ones.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void PlaceKernel(Index1D i, ArrayView<short> pcm, ArrayView<int> mapping, ArrayView<float> output, int channels, int first, int last, int outAt, float scale)
    {
        int n = i, frame = n / channels, from = mapping[n - frame * channels];
        if (from >= first && from <= last) output[outAt + n] = pcm[frame * (last - first + 1) + from - first] * scale;
        else if (from == SilentChannel && first == 0) output[outAt + n] = 0;
    }

    /// <summary>One thread a sample of the output: it adds what this stream's channels (<paramref name="first"/> to <paramref name="last"/>) give, each product rounded as in
    /// mapping_matrix_multiply_channel_out_short. The sums are whole numbers below 2^24 until the last stream scales them, so they are exact.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void MixKernel(Index1D i, ArrayView<short> pcm, ArrayView<int> matrix, ArrayView<float> output, int channels, int first, int last, int outAt, float scale)
    {
        int n = i, frame = n / channels, row = n - frame * channels, sum = 0;
        for (int c = first; c <= last; c++) sum += matrix[c * channels + row] * pcm[frame * (last - first + 1) + c - first] + 16384 >> 15;
        float before = first == 0 ? 0 : output[outAt + n];
        output[outAt + n] = (before + sum) * scale;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var s in _streams) s.Dispose();
        _table.Dispose();
        _packet.Dispose();
        _pcm.Dispose();
    }
}
