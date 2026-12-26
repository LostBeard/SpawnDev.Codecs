// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// V1 GPU Vorbis audio packet encoder. Wraps the existing CPU
// VorbisAudioEncoder for setup metadata + 3-header-packet emission +
// Ogg framing (all metadata-struct-setup work allowed under the
// CARDINAL rule), and dispatches a 6-kernel chain for the per-packet
// codec-data math:
//
//   1. Window apply           (per-sample parallel)
//   2. Forward MDCT + 4/N     (per-bin parallel)
//   3. Floor fit (peak + Y)   (single thread, halfBlock bins)
//   4. Floor curve render     (single thread, 2-point floor over halfBlock bins)
//   5. Divide + quantize      (per-bin parallel)
//   6. Bitstream emit         (single thread, halfBlock codewords)
//
// The single-thread stages are bounded by one packet (BlockSize / 2 bins or codewords, at most 4096 for a
// Vorbis block), never by the stream: every packet is its own launch chain.
//
// Each stage is one of the Vorbis GPU primitives shipped previously.
// The integration class only orchestrates dispatches + buffer mgmt.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>
/// V1 GPU Vorbis audio encoder. Per-packet encode runs entirely on
/// the accelerator; setup + Ogg framing run on host (metadata only).
/// </summary>
[Obsolete("The first Vorbis encoder: mono, one block size, no psychoacoustics. Use OggVorbisEncoder for files or VorbisEncoderGpu for packets.")]
public sealed class VorbisAudioEncoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly VorbisAudioEncoderOptions _opts;
    private readonly VorbisIdentificationHeader _ident;
    private readonly VorbisSetupHeader _setup;
    private readonly VorbisFloor1Config _floorCfg;
    private readonly int _endpointBits;
    private readonly int _modeBits;

    // Pre-uploaded constant buffers (lifetime = encoder lifetime).
    private readonly MemoryBuffer1D<float, global::ILGPU.Stride1D.Dense> _dInverseDb;
    private readonly MemoryBuffer1D<uint, global::ILGPU.Stride1D.Dense> _dClassbookCodes;
    private readonly MemoryBuffer1D<int, global::ILGPU.Stride1D.Dense> _dClassbookLengths;
    private readonly MemoryBuffer1D<uint, global::ILGPU.Stride1D.Dense> _dResidueBookCodes;
    private readonly MemoryBuffer1D<int, global::ILGPU.Stride1D.Dense> _dResidueBookLengths;
    private readonly MemoryBuffer1D<int, global::ILGPU.Stride1D.Dense> _dXList;

    // Compiled kernels. They load lazily (EnsureKernelsAsync, awaited by every entry point): the constructor compiles
    // nothing, so creating an encoder never holds a browser page's thread, and each compile yields to the event loop first.
    private Action<Index1D, ArrayView<float>, int, int, ArrayView<float>>
        _inputWindowKernel = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, int> _windowKernel = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, int> _mdctKernel = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, int, float> _floorFitKernel = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<byte>, int, int, int> _floorRenderKernel = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, int, float, int> _divQuantKernel = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, ArrayView<int>, EmitPacketParams> _emitKernel = null!;
    private Task? _kernelsLoad;

    /// <summary>Construct + bind to the accelerator. One-time setup uploads; compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public VorbisAudioEncoderGpu(Accelerator accelerator, VorbisAudioEncoderOptions options)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        ArgumentNullException.ThrowIfNull(options);
        // Same rule as the CPU VorbisAudioEncoder (Vorbis I: 64..8192, power of 2); it also bounds the
        // single-thread floor fit / emit stages at 4096 bins per launch.
        if (options.BlockSize < 64 || options.BlockSize > 8192 || (options.BlockSize & (options.BlockSize - 1)) != 0)
            throw new ArgumentException(
                $"BlockSize must be a power of 2 in [64, 8192], got {options.BlockSize}.", nameof(options));
        _accelerator = accelerator;
        _opts = options;
        // Resolve the identification + setup headers once, at construction
        // time, and store them as fields. This is the metadata-struct-setup
        // carve-out per CLAUDE.md cardinal rule. After this point the GPU
        // encoder needs no CPU encoder instance for production work.
        (_ident, _setup) = VorbisHeaderPackBuilder.BuildResolvedHeaders(options);

        _floorCfg = (VorbisFloor1Config)_setup.Floors[0];
        _endpointBits = _floorCfg.Multiplier switch { 1 => 8, 2 => 7, 3 => 7, _ => 6 };

        int modeCount = _setup.Modes.Length;
        _modeBits = VorbisMath.Ilog(modeCount - 1);

        // Build classbook + residue book code/length tables.
        var classCb = VorbisCodebookEncoder.BuildCodewords(_setup.Codebooks[0].Lengths);
        var residueCb = VorbisCodebookEncoder.BuildCodewords(_setup.Codebooks[1].Lengths);
        var classCodes = new uint[classCb.Length];
        var classLens = new int[classCb.Length];
        for (int i = 0; i < classCb.Length; i++) { classCodes[i] = classCb[i].code; classLens[i] = classCb[i].length; }
        var residueCodes = new uint[residueCb.Length];
        var residueLens = new int[residueCb.Length];
        for (int i = 0; i < residueCb.Length; i++) { residueCodes[i] = residueCb[i].code; residueLens[i] = residueCb[i].length; }

        // Upload constants.
        _dInverseDb = accelerator.Allocate1D<float>(256);
        _dInverseDb.View.CopyFromCPU(VorbisFloor1InverseDbGpu.BuildInverseDbTable());
        _dClassbookCodes = accelerator.Allocate1D<uint>(classCodes.Length);
        _dClassbookCodes.View.CopyFromCPU(classCodes);
        _dClassbookLengths = accelerator.Allocate1D<int>(classLens.Length);
        _dClassbookLengths.View.CopyFromCPU(classLens);
        _dResidueBookCodes = accelerator.Allocate1D<uint>(residueCodes.Length);
        _dResidueBookCodes.View.CopyFromCPU(residueCodes);
        _dResidueBookLengths = accelerator.Allocate1D<int>(residueLens.Length);
        _dResidueBookLengths.View.CopyFromCPU(residueLens);
        _dXList = accelerator.Allocate1D<int>(_floorCfg.XList.Length);
        _dXList.View.CopyFromCPU(_floorCfg.XList);
    }

    /// <summary>Load every kernel once (awaited loads: each compile yields to the browser's event loop first).</summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _inputWindowKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, int, int, ArrayView<float>>(VorbisEncodeInputWindowKernel),
            async () => _windowKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, ArrayView<float>, int>(VorbisEncodeWindowKernel),
            async () => _mdctKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, ArrayView<float>, int>(VorbisEncodeMdctKernel),
            async () => _floorFitKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, int, float>(VorbisEncodeFloorFitKernel),
            async () => _floorRenderKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>,
                ArrayView<int>, ArrayView<byte>, int, int, int>(VorbisEncodeFloorRenderKernel),
            async () => _divQuantKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>, int, float, int>(VorbisEncodeDivQuantKernel),
            async () => _emitKernel = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>,
                ArrayView<uint>, ArrayView<int>, ArrayView<uint>, ArrayView<int>,
                ArrayView<int>, EmitPacketParams>(VorbisEncodeEmitKernel));
    }

    /// <summary>
    /// Compile and load every kernel the encoder uses, then encode one built-in packet, so the first real encode does not
    /// wait for them. On browser backends the first compile of the shaders can take tens of seconds; call this early. The
    /// loads start together (a browser builds their pipelines side by side) and yield to the browser's event loop before each
    /// compile (WebGPU builds the pipelines asynchronously), so the page keeps painting and answering input meanwhile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        await EnsureKernelsAsync();
        var block = new float[_opts.BlockSize];
        for (int i = 0; i < block.Length; i++) block[i] = 0.25f * MathF.Sin(i * 0.0627f);
        await EncodeAudioPacketAsync(block);
    }

    /// <summary>Identification header (resolved once at construction).</summary>
    public VorbisIdentificationHeader Identification => _ident;

    /// <summary>Setup header (resolved once at construction).</summary>
    public VorbisSetupHeader Setup => _setup;

    /// <summary>
    /// Encode one audio packet from a single block of mono PCM. Returns
    /// the bitstream bytes for that packet (the same bytes
    /// VorbisAudioEncoder.EncodeAudioPacket would produce).
    /// </summary>
    public async Task<byte[]> EncodeAudioPacketAsync(ReadOnlyMemory<float> block)
    {
        int n = _opts.BlockSize;
        if (block.Length != n)
            throw new ArgumentException($"block must be {n} samples, got {block.Length}.");
        await EnsureKernelsAsync();

        // Upload the input PCM block once (necessary I/O - source comes
        // from outside the accelerator) and delegate to the GPU-input
        // overload that runs the kernel chain.
        using var dInput = _accelerator.Allocate1D<float>(n);
        dInput.View.CopyFromCPU(block.ToArray());
        return await EncodePacketFromGpuInputAsync(dInput.View);
    }

    /// <summary>
    /// Encode one audio packet from a per-packet input buffer that is
    /// already on the accelerator. Used by <see cref="EncodeStreamAsync"/>
    /// to avoid the per-packet host -> GPU round-trip when the source
    /// PCM lives on the GPU already.
    /// </summary>
    private async Task<byte[]> EncodePacketFromGpuInputAsync(ArrayView<float> dInput)
    {
        int n = _opts.BlockSize;
        int half = n / 2;

        var floorCfg = _floorCfg;
        const float headroom = 1.25f;
        const float residueRange = 2.0f;
        const int residueBookEntries = 1024;

        long worstCaseBytes = (long)half * 4 + 256;

        using var dWindowed = _accelerator.Allocate1D<float>(n);
        using var dSpectrum = _accelerator.Allocate1D<float>(half);
        using var dPosteriors = _accelerator.Allocate1D<int>(2);
        using var dFloorCurve = _accelerator.Allocate1D<float>(half);
        using var dResidueQ = _accelerator.Allocate1D<int>(half);
        using var dScratchInt = _accelerator.Allocate1D<int>(2 * 2);  // 2 * values
        using var dScratchByte = _accelerator.Allocate1D<byte>(2);
        using var dOutBytes = _accelerator.Allocate1D<byte>(worstCaseBytes);
        using var dOutLen = _accelerator.Allocate1D<long>(1);

        // Pre-zero all scratch + output buffers via GPU-side memset
        // (avoids allocating zero-filled CPU arrays and uploading them).
        dWindowed.View.MemSetToZero();
        dSpectrum.View.MemSetToZero();
        dPosteriors.View.MemSetToZero();
        dFloorCurve.View.MemSetToZero();
        dResidueQ.View.MemSetToZero();
        dScratchInt.View.MemSetToZero();
        dScratchByte.View.MemSetToZero();
        dOutBytes.View.MemSetToZero();
        dOutLen.View.MemSetToZero();

        // 1. Window apply (parallel over n samples).
        _windowKernel(new Index1D(n), dInput, dWindowed.View, n);

        // 2. Forward MDCT + 4/N scale (parallel over half bins).
        _mdctKernel(new Index1D(half), dWindowed.View, dSpectrum.View, half);

        // 3. Floor fit (single thread).
        _floorFitKernel(new Index1D(1), dSpectrum.View, _dInverseDb.View, dPosteriors.View, half, headroom);

        // 4. Floor curve render (single thread; 2-endpoint floor).
        _floorRenderKernel(new Index1D(1),
            _dXList.View, dPosteriors.View,
            dFloorCurve.View, _dInverseDb.View,
            dScratchInt.View, dScratchByte.View,
            /*values*/ 2, floorCfg.Multiplier, half);

        // 5. Divide + quantize (parallel over half bins).
        _divQuantKernel(new Index1D(half),
            dSpectrum.View, dFloorCurve.View, dResidueQ.View,
            half, residueRange, residueBookEntries);

        // 6. Bitstream emit (single thread; reads posteriors directly from
        //    dPosteriors so the entire pipeline stays GPU-resident - no
        //    intermediate sync, no host round-trip, and the same kernel
        //    works for batch dispatch where each packet has its own
        //    2-int posteriors slot).
        var emitParams = new EmitPacketParams
        {
            Count = half,
            EndpointBits = _endpointBits,
            ModeBits = _modeBits,
        };
        _emitKernel(new Index1D(1),
            dOutBytes.View, dOutLen.View, dResidueQ.View,
            _dClassbookCodes.View, _dClassbookLengths.View,
            _dResidueBookCodes.View, _dResidueBookLengths.View,
            dPosteriors.View,
            emitParams);
        await _accelerator.SynchronizeAsync();

        long outLen = (await dOutLen.CopyToHostAsync())[0];
        // Real per-backend partial readback (SpawnDev.ILGPU 4.9.3+).
        var result = await dOutBytes.View.SubView(0, outLen).CopyToHostAsync();
        return result;
    }

    /// <summary>
    /// Batch-encode <paramref name="blocks"/> independent audio packets
    /// in parallel. Each block is one BlockSize-sample input. Returns
    /// the encoded bitstream bytes for each packet, in order. Equivalent
    /// in output to N sequential <see cref="EncodeAudioPacketAsync"/>
    /// calls but dispatches every kernel exactly once with extent
    /// scaling in the packet axis - 6 dispatches total instead of 6*N.
    /// </summary>
    public async Task<byte[][]> EncodeAudioPacketsBatchAsync(
        IReadOnlyList<ReadOnlyMemory<float>> blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        int N = blocks.Count;
        if (N == 0) return Array.Empty<byte[]>();
        int n = _opts.BlockSize;
        int half = n / 2;
        for (int i = 0; i < N; i++)
        {
            if (blocks[i].Length != n)
                throw new ArgumentException(
                    $"block[{i}] must be {n} samples, got {blocks[i].Length}.");
        }
        await EnsureKernelsAsync();

        var floorCfg = _floorCfg;
        const float headroom = 1.25f;
        const float residueRange = 2.0f;
        const int residueBookEntries = 1024;
        long worstCaseBytes = (long)half * 4 + 256;

        // Per-packet stride buffers. Each thread writes to its own slot
        // so the batch dispatches don't conflict on shared memory.
        using var dInput = _accelerator.Allocate1D<float>((long)N * n);
        using var dWindowed = _accelerator.Allocate1D<float>((long)N * n);
        using var dSpectrum = _accelerator.Allocate1D<float>((long)N * half);
        using var dPosteriors = _accelerator.Allocate1D<int>((long)N * 2);
        using var dFloorCurve = _accelerator.Allocate1D<float>((long)N * half);
        using var dResidueQ = _accelerator.Allocate1D<int>((long)N * half);
        using var dScratchInt = _accelerator.Allocate1D<int>((long)N * 4);  // 2 * values per packet
        using var dScratchByte = _accelerator.Allocate1D<byte>((long)N * 2);
        using var dOutBytes = _accelerator.Allocate1D<byte>((long)N * worstCaseBytes);
        using var dOutLen = _accelerator.Allocate1D<long>(N);

        dWindowed.View.MemSetToZero();
        dSpectrum.View.MemSetToZero();
        dPosteriors.View.MemSetToZero();
        dFloorCurve.View.MemSetToZero();
        dResidueQ.View.MemSetToZero();
        dScratchInt.View.MemSetToZero();
        dScratchByte.View.MemSetToZero();
        dOutBytes.View.MemSetToZero();
        dOutLen.View.MemSetToZero();

        // Upload all packet inputs into per-packet slots. One Allocate1D
        // upload per packet (necessary I/O - the source comes from outside
        // the accelerator); with N small packets this is dominated by
        // dispatch overhead, not data volume.
        for (int p = 0; p < N; p++)
        {
            var slot = dInput.View.SubView((long)p * n, n);
            slot.CopyFromCPU(blocks[p].ToArray());
        }

        // Dispatch the existing single-packet kernels per packet via
        // host-side SubViews. No host syncs between - the accelerator
        // stream queues all 6*N dispatches and the GPU executes them
        // in dependency order. This is 6*N dispatches vs the 6 a true
        // batch kernel would do, but the per-packet kernels have the
        // SAME binding count + signature as proven single-packet runs,
        // sidestepping the WebGPU bind-group / Wasm codegen issues that
        // tripped the Index2D/Index1D batch-kernel approach.
        var emitParams = new EmitPacketParams
        {
            Count = half,
            EndpointBits = _endpointBits,
            ModeBits = _modeBits,
        };
        // 6 launches per packet before the one wait: pace them (the browser's
        // command encoder must not collect a long queue).
        var pacer = new LaunchPacer(_accelerator);
        for (int p = 0; p < N; p++)
        {
            var dInputP = dInput.View.SubView((long)p * n, n);
            var dWindowedP = dWindowed.View.SubView((long)p * n, n);
            var dSpectrumP = dSpectrum.View.SubView((long)p * half, half);
            var dPosteriorsP = dPosteriors.View.SubView((long)p * 2, 2);
            var dFloorCurveP = dFloorCurve.View.SubView((long)p * half, half);
            var dResidueQP = dResidueQ.View.SubView((long)p * half, half);
            var dScratchIntP = dScratchInt.View.SubView((long)p * 4, 4);
            var dScratchByteP = dScratchByte.View.SubView((long)p * 2, 2);
            var dOutBytesP = dOutBytes.View.SubView((long)p * worstCaseBytes, worstCaseBytes);
            var dOutLenP = dOutLen.View.SubView(p, 1);

            _windowKernel(new Index1D(n), dInputP, dWindowedP, n);
            await pacer.LaunchedAsync();
            _mdctKernel(new Index1D(half), dWindowedP, dSpectrumP, half);
            await pacer.LaunchedAsync();
            _floorFitKernel(new Index1D(1), dSpectrumP, _dInverseDb.View, dPosteriorsP, half, headroom);
            await pacer.LaunchedAsync();
            _floorRenderKernel(new Index1D(1),
                _dXList.View, dPosteriorsP,
                dFloorCurveP, _dInverseDb.View,
                dScratchIntP, dScratchByteP,
                /*values*/ 2, floorCfg.Multiplier, half);
            await pacer.LaunchedAsync();
            _divQuantKernel(new Index1D(half),
                dSpectrumP, dFloorCurveP, dResidueQP,
                half, residueRange, residueBookEntries);
            await pacer.LaunchedAsync();
            _emitKernel(new Index1D(1),
                dOutBytesP, dOutLenP, dResidueQP,
                _dClassbookCodes.View, _dClassbookLengths.View,
                _dResidueBookCodes.View, _dResidueBookLengths.View,
                dPosteriorsP, emitParams);
            await pacer.LaunchedAsync();
        }

        await _accelerator.SynchronizeAsync();

        // Single readback of all per-packet lengths + all per-packet
        // output bytes. Walk the slots host-side (metadata-level
        // concatenation, allowed under cardinal rule).
        var lensHost = await dOutLen.CopyToHostAsync();
        var allBytes = await dOutBytes.CopyToHostAsync();
        var result = new byte[N][];
        for (int p = 0; p < N; p++)
        {
            long off = (long)p * worstCaseBytes;
            int len = (int)lensHost[p];
            result[p] = new byte[len];
            Array.Copy(allBytes, off, result[p], 0, len);
        }
        return result;
    }

    /// <summary>
    /// Encode a complete mono PCM stream to a valid .ogg byte sequence.
    /// 3 header packets (Identification + Comment + Setup) come from the
    /// CPU encoder helpers (metadata struct setup, allowed); per-block
    /// audio packets are encoded on GPU; OggPageWriter wraps everything.
    /// </summary>
    public async Task<byte[]> EncodeStreamAsync(
        ReadOnlyMemory<float> mono, string vendor = "SpawnDev.Codecs")
    {
        if (_opts.Channels != 1) throw new NotSupportedException();
        await EnsureKernelsAsync();
        var packets = new List<Container.Ogg.OggOutgoingPacket>();

        // 3 header packets via static helpers - no CPU encoder instance
        // dependency. Per CLAUDE.md the header packets are stream-init
        // metadata produced once per encoder; the static helpers take the
        // already-resolved Identification and Setup headers and emit the
        // canonical Vorbis header packet bytes.
        packets.Add(new Container.Ogg.OggOutgoingPacket
        {
            Data = VorbisHeaderPackBuilder.BuildIdentPacketBytes(_ident),
            GranulePosition = 0,
        });
        packets.Add(new Container.Ogg.OggOutgoingPacket
        {
            Data = VorbisHeaderPackBuilder.BuildCommentPacketBytes(vendor),
            GranulePosition = 0,
        });
        packets.Add(new Container.Ogg.OggOutgoingPacket
        {
            Data = VorbisHeaderPackBuilder.BuildSetupPacketBytes(_setup),
            GranulePosition = 0,
        });

        // Audio packets: one per block; first packet primes the overlap.
        int n = _opts.BlockSize;
        int half = n / 2;
        int totalSamples = mono.Length;
        int audioPackets = (int)Math.Ceiling((double)(totalSamples + half) / half);
        if (audioPackets < 2) audioPackets = 2;

        // Upload the entire mono PCM stream to the accelerator once. The
        // per-packet windowed input prep is then a GPU kernel dispatch
        // (no host-side per-sample loop, no host inputBuffer).
        using var dMono = _accelerator.Allocate1D<float>(totalSamples);
        using var dPacketInput = _accelerator.Allocate1D<float>(n);
        dMono.View.CopyFromCPU(mono.ToArray());

        long granule = 0;

        for (int p = 0; p < audioPackets; p++)
        {
            int srcStart = p * half - half;
            _inputWindowKernel(new Index1D(n),
                dMono.View, totalSamples, srcStart, dPacketInput.View);

            byte[] packet = await EncodePacketFromGpuInputAsync(dPacketInput.View);
            if (p > 0) granule += half;
            packets.Add(new Container.Ogg.OggOutgoingPacket
            {
                Data = packet,
                GranulePosition = granule,
            });
        }

        return Container.Ogg.OggPageWriter.WriteStream(
            (uint)Random.Shared.Next(1, int.MaxValue), packets);
    }

    /// <summary>Release every resource owned by this encoder.</summary>
    public void Dispose()
    {
        _dInverseDb.Dispose();
        _dClassbookCodes.Dispose();
        _dClassbookLengths.Dispose();
        _dResidueBookCodes.Dispose();
        _dResidueBookLengths.Dispose();
        _dXList.Dispose();
    }

    // ===========================================================================
    // Kernel entry points (thin wrappers around the existing primitives)
    // ===========================================================================

    /// <summary>
    /// Per-sample windowed input copy with zero-pad for the
    /// EncodeStreamAsync per-packet input prep.
    /// </summary>
    private static void VorbisEncodeInputWindowKernel(
        Index1D idx, ArrayView<float> srcMono, int totalSamples, int srcStart,
        ArrayView<float> dst)
    {
        VorbisInputWindowGpu.WindowedCopyAt(
            srcMono, 0, totalSamples, srcStart, dst, 0, idx.X);
    }

    private static void VorbisEncodeWindowKernel(
        Index1D idx, ArrayView<float> input, ArrayView<float> output, int n)
    {
        if (idx >= n) return;
        VorbisWindowGpu.ApplyWindowAt(input, 0, output, 0, idx, n);
    }

    private static void VorbisEncodeMdctKernel(
        Index1D idx, ArrayView<float> input, ArrayView<float> output, int n)
    {
        if (idx >= n) return;
        VorbisFwdMdctScaledGpu.ForwardScaledAt(input, 0, output, 0, n, idx);
    }

    private static void VorbisEncodeFloorFitKernel(
        Index1D _, ArrayView<float> spectrum, ArrayView<float> inverseDb,
        ArrayView<int> posteriors, int halfBlock, float headroom)
    {
        VorbisEncoderFloorFitGpu.FitFloorEndpoints(
            spectrum, 0, halfBlock, headroom,
            inverseDb, 0, posteriors, 0);
    }

    private static void VorbisEncodeFloorRenderKernel(
        Index1D _,
        ArrayView<int> xList, ArrayView<int> decodedY,
        ArrayView<float> curveOut, ArrayView<float> inverseDb,
        ArrayView<int> scratchInt, ArrayView<byte> scratchByte,
        int values, int multiplier, int halfBlock)
    {
        VorbisFloor1RenderCurveGpu.Render(
            xList, 0, values,
            decodedY, 0,
            multiplier, halfBlock,
            curveOut, 0,
            inverseDb, 0,
            scratchInt, 0,
            scratchByte, 0);
    }

    private static void VorbisEncodeDivQuantKernel(
        Index1D idx,
        ArrayView<float> spectrum, ArrayView<float> floor, ArrayView<int> output,
        int count, float residueRange, int bookEntries)
    {
        if (idx >= count) return;
        VorbisEncoderHelpersGpu.DivideQuantizeAt(
            spectrum, 0, floor, 0, output, 0,
            idx, residueRange, bookEntries);
    }

    private static void VorbisEncodeEmitKernel(
        Index1D _,
        ArrayView<byte> outBuf, ArrayView<long> outLen, ArrayView<int> residueQ,
        ArrayView<uint> classCodes, ArrayView<int> classLens,
        ArrayView<uint> resCodes, ArrayView<int> resLens,
        ArrayView<int> posteriors,
        EmitPacketParams p)
    {
        // Read posteriors directly from the device buffer (kept GPU-resident
        // from FloorFitKernel output) instead of round-tripping to host
        // scalars - avoids a per-packet sync barrier and unblocks the batch
        // dispatch path where every packet's emit reads from its own
        // posteriors slot.
        int y0 = posteriors[0];
        int y1 = posteriors[1];
        VorbisEncoderBitstreamEmitGpu.EmitPacket(
            outBuf, outLen, residueQ, 0, p.Count,
            y0, y1,
            p.EndpointBits, p.ModeBits,
            classCodes, 0, classLens, 0,
            resCodes, 0, resLens, 0);
    }

    /// <summary>Packed scalar args for the bitstream emit kernel.</summary>
    public struct EmitPacketParams
    {
        /// <summary>Residue entry count (= halfBlock).</summary>
        public int Count;
        /// <summary>Bits per floor endpoint (8/7/7/6).</summary>
        public int EndpointBits;
        /// <summary>ilog(modes - 1); 0 for single-mode.</summary>
        public int ModeBits;
    }

}
