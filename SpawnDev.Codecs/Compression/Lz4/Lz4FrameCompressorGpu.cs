// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// LZ4 frame compressor on the accelerator, byte-identical with liblz4 1.10.0 (LZ4F_compressFrame) at every level, with every block size and with blocks of
// their own or linked: the frame header (optional content size), each block as liblz4 writes it or stored raw when it does not shrink, optional block
// checksums, the end mark, an optional content checksum; with a dictionary as LZ4F_compressFrame_usingCDict. Any LZ4 decoder reads it. CompressBlockAsync writes
// one block without a frame, as LZ4_compress_fast and LZ4_compress_HC do. Lz4BlockEncoder writes the blocks - except for INDEPENDENT 64 KB blocks without a
// dictionary at the fast levels (0 and 1, any acceleration; the same as liblz4 1.9.4), the fastest configuration, which this file's own kernels do:
//
// Why exactly this configuration: a 64 KB block takes liblz4's byU16 path (input < LZ4_64Klimit), and before every
// independent block LZ4_prepareTable clears the hash table (currentOffset + size >= 0xFFFF after a full block, or the
// table is fresh), so each block compresses exactly as a fresh LZ4_compress_fast_extState with dstCapacity = size - 1
// (limitedOutput: liblz4 gives up as soon as its conservative bound says the block would not shrink, and the frame
// then stores it raw). Every block is independent, so every block is one GPU thread.
//
// One thread per block walks LZ4_compress_generic_validated (byU16, noDict, limitedOutput) as a resumable state
// machine: a launch stops once it has advanced Budget input positions and the next launch continues from the saved
// state (search position, step, skip counter, pending token), so no launch grows with the block. Blocks run in waves of
// waveBlocks (each needs an 8192-entry hash table); after a wave, one thread lays the wave's blocks out after the
// previous ones (running output position in device memory), then one thread per output byte copies them (compressed
// bytes from the wave's slots, raw blocks straight from the input) and one thread per block writes its header and
// checksum. The content checksum (XXH32 of the whole input, serial by definition) runs as a chain of bounded launches.
// Nothing but the final length crosses to the host.
//
// API shape: the same three overloads as the codecs (ArrayView1D / managed / browser TypedArray).

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Compression.Lz4;

/// <summary>LZ4 compressor on the accelerator, for frames and for blocks without one: byte-identical with liblz4 1.10.0 with the same settings.</summary>
public sealed class Lz4FrameCompressorGpu : IDisposable
{
    /// <summary>The block size of the fast levels' own kernel, and the default (block size ID 4).</summary>
    public const int BlockSize = 64 * 1024;
    /// <summary>Default blocks of 64 KB compressed at once (each holds an 8192-entry hash table and a 64 KB slot).</summary>
    public const int DefaultWaveBlocks = 512;
    /// <summary>Input positions one block advances per launch.</summary>
    public const int Budget = 8192;
    /// <summary>Content checksum stripes (16 bytes) per launch.</summary>
    public const int ChecksumStripes = 65536;

    internal const int HashLog = 13, HashSize = 1 << HashLog;
    internal const int MinMatch = 4, LastLiterals = 5, MfLimit = 12, MinLength = MfLimit + 1, SkipTrigger = 6;
    private const int Magic = 0x184D2204;

    // Per-block state ints.
    internal const int SPhase = 0, SIp = 1, SAnchor = 2, SOp = 3, SForwardH = 4, SForwardIp = 5, SStep = 6, SSearchNb = 7,
        SMatch = 8, STokenPos = 9, SToken = 10, SResult = 11;
    internal const int StateInts = 12;
    internal const int PhInit = 0, PhTop = 1, PhSearch = 2, PhMatch = 3, PhLast = 4, PhDone = 5;

    // prm ints: see Lz4Meta.
    internal const int PLength = Lz4Meta.Length, PBlocks = Lz4Meta.Blocks, PFlags = Lz4Meta.Flags, PAccel = Lz4Meta.Acceleration, PPos = Lz4Meta.Position,
        PUnfinished = Lz4Meta.Unfinished, PHeader = Lz4Meta.Header, PTotal = Lz4Meta.Total, PXxh = Lz4Meta.Checksum;
    internal const int PrmInts = Lz4Meta.Size;
    internal const int FlagContentSize = Lz4Meta.FlagContentSize, FlagBlockChecksum = Lz4Meta.FlagBlockChecksum, FlagContentChecksum = Lz4Meta.FlagContentChecksum;

    /// <summary>Bytes of a wave slot: the block (at most its size) + slack.</summary>
    private const int SlotBytes = BlockSize + 16;

    private readonly Accelerator _accelerator;
    private readonly int _waveBlocks;
    private readonly LaunchPacer _pacer;
    // Loaded lazily by EnsureKernelsAsync (awaited loads; the constructor compiles nothing).
    private Task? _kernelsLoad, _frameLoad;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clearTables = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _step = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _layout = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _copy = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _blockHeaders = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _header = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>> _tail = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int> _xxhStripes = null!;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _prm;
    private readonly StageBuffer<int> _state, _table, _offsets;
    // _empty: the input view of an empty input (WebGPU refuses one buffer bound to two read_write slots).
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _empty;
    private readonly StageBuffer<byte> _slots, _stageIn, _stageOut;
    private readonly Lz4BlockEncoder _blockEncoder;

    /// <summary>
    /// Compiles no kernels (see <see cref="WarmUpAsync()"/>) and takes no working memory yet. A call takes ~98 KB for each block of a wave (~50 MB with the default
    /// <paramref name="waveBlocks"/>); the other levels, larger blocks and linked ones take waves of 8 MB at most (4 MB in a browser) and 10 to 27 bytes for each of their bytes.
    /// </summary>
    public Lz4FrameCompressorGpu(Accelerator accelerator, int waveBlocks = DefaultWaveBlocks)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (waveBlocks < 1 || waveBlocks > 32768) throw new ArgumentOutOfRangeException(nameof(waveBlocks));
        _accelerator = accelerator;
        _waveBlocks = waveBlocks;
        _pacer = new LaunchPacer(accelerator);
        _prm = accelerator.Allocate1D<int>(PrmInts);
        _state = new StageBuffer<int>(accelerator);
        _table = new StageBuffer<int>(accelerator);
        _offsets = new StageBuffer<int>(accelerator);
        _slots = new StageBuffer<byte>(accelerator);
        _blockEncoder = new Lz4BlockEncoder(accelerator, (long)waveBlocks * BlockSize);
        _empty = accelerator.Allocate1D<byte>(1);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
    }

    /// <summary>Tests: the class that writes the blocks of all other configurations.</summary>
    internal Lz4BlockEncoder BlockEncoder => _blockEncoder;

    /// <summary>Compiles the kernels of the default options now (the first call does otherwise). Awaited loads: each compile yields to the
    /// browser's event loop first.</summary>
    public Task WarmUpAsync() => WarmUpAsync(new Lz4FrameOptions());

    /// <summary>Compiles the kernels that calls with these options need, whatever the input's length.</summary>
    public Task WarmUpAsync(Lz4FrameOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        return EnsureKernelsAsync(options, options.Level < 2 && options.Dictionary.IsEmpty, Lz4BlockEncoder.Writes(options, int.MaxValue));
    }

    /// <summary>Compiles the kernels that <see cref="CompressBlockAsync(ReadOnlyMemory{byte}, Lz4BlockOptions?)"/> needs with these options.</summary>
    public Task WarmUpAsync(Lz4BlockOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return _blockEncoder.EnsureKernelsAsync(options.Checked(), plain: true);
    }

    private Task EnsureKernelsAsync(Lz4FrameOptions options, bool own, bool others)
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        var loads = new List<Func<Task>>
        {
            () => KernelLoadBatch.Once(ref _frameLoad, a,
                async () => _header = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(HeaderKernel),
                async () => _tail = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>>(TailKernel),
                async () => _xxhStripes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int>(ContentStripesKernel)),
        };
        if (own)
            loads.Add(() => KernelLoadBatch.Once(ref _kernelsLoad, a,
                async () => _clearTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(ClearKernel),
                async () => _step = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(StepKernel),
                async () => _layout = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(LayoutKernel),
                async () => _copy = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(CopyKernel),
                async () => _blockHeaders = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(BlockHeaderKernel)));
        if (others) loads.Add(() => _blockEncoder.EnsureKernelsAsync(options, plain: false));
        return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    /// <summary>Largest frame <paramref name="length"/> input bytes can produce with any options.</summary>
    public static long GetMaxCompressedSize(long length)
    {
        long blocks = (length + BlockSize - 1) / BlockSize;
        return 4 + 2 + 8 + 4 + 1 + blocks * (4 + BlockSize + 4) + 4 + 4;
    }

    /// <summary>The most bytes that <see cref="CompressBlockAsync(ReadOnlyMemory{byte}, Lz4BlockOptions?)"/> takes.</summary>
    public const int MaxBlockLength = 1 << Lz4FrameOptions.PlainShift;

    /// <summary>Largest block without a frame that <paramref name="length"/> input bytes can produce (LZ4_compressBound).</summary>
    public static long GetMaxCompressedBlockSize(long length) => length + length / 255 + 16;

    // ------------------------------------------------------------------
    // Overloads
    // ------------------------------------------------------------------

    /// <summary>
    /// Compresses the first <paramref name="length"/> bytes of <paramref name="input"/> into an LZ4 frame at the start of
    /// <paramref name="output"/> (at least <see cref="GetMaxCompressedSize"/> bytes); returns the frame's length.
    /// </summary>
    public async Task<int> CompressAsync(ArrayView1D<byte, Stride1D.Dense> input, int length, ArrayView1D<byte, Stride1D.Dense> output, Lz4FrameOptions? options = null)
    {
        options ??= new Lz4FrameOptions();
        options.Validate();
        if (length < 0 || length > input.Length) throw new ArgumentOutOfRangeException(nameof(length), $"{length} bytes; the input holds {input.Length}.");
        long cap = GetMaxCompressedSize(length);
        if (cap > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(length), "The frame must stay under 2 GiB per call.");
        if (output.Length < cap) throw new ArgumentException($"The output holds {output.Length} bytes; {cap} are needed (GetMaxCompressedSize).", nameof(output));

        bool others = length > 0 && Lz4BlockEncoder.Writes(options, length);
        await EnsureKernelsAsync(options, length > 0 && !others, others);
        int flags = (options.StoreContentSize && length > 0 ? FlagContentSize : 0)
                  | (options.BlockChecksum ? FlagBlockChecksum : 0)
                  | (options.ContentChecksum ? FlagContentChecksum : 0)
                  | (options.DictionaryId != 0 ? Lz4Meta.FlagDictionaryId : 0);
        var prm = new int[PrmInts];
        _blockEncoder.Describe(prm, options, length, plain: false);
        int blocks = (int)((length + (1L << prm[Lz4Meta.BlockShift]) - 1) >> prm[Lz4Meta.BlockShift]);
        if (prm[Lz4Meta.Linked] != 0) flags |= Lz4Meta.FlagLinked;
        prm[PBlocks] = blocks;
        prm[PFlags] = flags;
        prm[Lz4Meta.DictionaryId] = unchecked((int)options.DictionaryId);
        _prm.View.CopyFromCPU(prm);

        // The kernels read the input's length from this view (the copy kernel bounds the last block with it).
        var data = length > 0 ? input.SubView(0, length) : _empty.View;
        _header(1, output, _prm.View);
        if (others) await _blockEncoder.EncodeAsync(data, length, output, _prm.View, prm, options);
        else
        {
            int most = Math.Min(blocks, _waveBlocks);
            _state.Ensure((long)most * StateInts);
            _table.Ensure((long)most * HashSize);
            _offsets.Ensure(most);
            _slots.Ensure((long)most * SlotBytes);
        }
        for (int waveBase = 0; !others && waveBase < blocks; waveBase += _waveBlocks)
        {
            int count = Math.Min(_waveBlocks, blocks - waveBase);
            _clearTables(count * HashSize, _table.View, _state.View);
            int steps = BlockSize / Budget + 2;
            for (int s = 0; s < steps; s++)
            {
                _step(count, data, _slots.View, _table.View, _state.View, _prm.View, waveBase);
                await _pacer.LaunchedAsync();
            }
            _layout(1, _state.View, _offsets.View, _prm.View, count, waveBase);
            _copy(count * SlotBytes, data, _slots.View, output, _state.View, _offsets.View, waveBase);
            _blockHeaders(count, output, _state.View, _offsets.View, _prm.View, waveBase);
            await _pacer.LaunchedAsync();
        }
        if (options.ContentChecksum)
        {
            int stripes = length / 16;
            for (int done = 0; done < stripes; done += ChecksumStripes)
            {
                _xxhStripes(1, data, _prm.View, done);
                await _pacer.LaunchedAsync();
            }
        }
        _tail(1, data, output, _prm.View);
        await _accelerator.SynchronizeAsync();
        var result = await _prm.View.SubView(PUnfinished, 3).CopyToHostAsync();
        if (result[0] != 0) throw new InvalidOperationException($"LZ4 compressor: {result[0]} blocks did not finish in their launch budget (bug).");
        return result[2];
    }

    /// <summary>Compresses <paramref name="data"/> into a new LZ4 frame.</summary>
    public async Task<byte[]> CompressAsync(ReadOnlyMemory<byte> data, Lz4FrameOptions? options = null)
    {
        var src = _stageIn.Ensure(data.Length);
        var dst = _stageOut.Ensure(GetMaxCompressedSize(data.Length));
        if (data.Length > 0) DeviceTransfer.Upload(src, data.Span);
        int n = await CompressAsync(src, data.Length, dst, options);
        return await DeviceTransfer.DownloadAsync(dst, n);
    }

    /// <summary>Compresses the bytes of <paramref name="data"/> into a new LZ4 frame (the bytes never enter the .NET heap); the caller disposes the result.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> CompressAsync(TypedArray data, Lz4FrameOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        long byteLength = data.ByteLength;
        if (byteLength > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(data), "At most 2^31 - 1 bytes per call.");
        int length = (int)byteLength;
        var src = _stageIn.Ensure(length);
        var dst = _stageOut.Ensure(GetMaxCompressedSize(length));
        if (length > 0) DeviceTransfer.Upload(src, data);
        int n = await CompressAsync(src, length, dst, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(dst, n);
    }

    // ------------------------------------------------------------------
    // Blocks without a frame
    // ------------------------------------------------------------------

    /// <summary>
    /// Compresses the first <paramref name="length"/> bytes of <paramref name="input"/> (at most <see cref="MaxBlockLength"/>) into one block without a frame at the start of
    /// <paramref name="output"/> (at least <see cref="GetMaxCompressedBlockSize"/> bytes); returns the block's length. It is what LZ4_compress_fast (levels 0 and 1) and LZ4_compress_HC
    /// write when there is room enough. Such a block says neither how long it is nor how much it holds: the reader has to know. Data that do not shrink become a little larger.
    /// </summary>
    public async Task<int> CompressBlockAsync(ArrayView1D<byte, Stride1D.Dense> input, int length, ArrayView1D<byte, Stride1D.Dense> output, Lz4BlockOptions? options = null)
    {
        var o = (options ?? new Lz4BlockOptions()).Checked();
        if (length < 0 || length > input.Length) throw new ArgumentOutOfRangeException(nameof(length), $"{length} bytes; the input holds {input.Length}.");
        if (length > MaxBlockLength) throw new ArgumentOutOfRangeException(nameof(length), $"A block holds {MaxBlockLength} bytes at most.");
        long cap = GetMaxCompressedBlockSize(length);
        if (output.Length < cap) throw new ArgumentException($"The output holds {output.Length} bytes; {cap} are needed (GetMaxCompressedBlockSize).", nameof(output));
        if (length == 0)
        {
            // a token without literals and without a match
            DeviceTransfer.Upload(output.SubView(0, 1), new byte[1]);
            return 1;
        }
        await _blockEncoder.EnsureKernelsAsync(o, plain: true);
        var prm = new int[PrmInts];
        _blockEncoder.Describe(prm, o, length, plain: true);
        _prm.View.CopyFromCPU(prm);
        await _blockEncoder.EncodeAsync(input.SubView(0, length), length, output, _prm.View, prm, o);
        await _accelerator.SynchronizeAsync();
        return (await _prm.View.SubView(PPos, 1).CopyToHostAsync())[0];
    }

    /// <summary>Compresses <paramref name="data"/> into a new block without a frame; see <see cref="CompressBlockAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, Lz4BlockOptions?)"/>.</summary>
    public async Task<byte[]> CompressBlockAsync(ReadOnlyMemory<byte> data, Lz4BlockOptions? options = null)
    {
        var src = _stageIn.Ensure(Math.Max(1, data.Length));
        var dst = _stageOut.Ensure(GetMaxCompressedBlockSize(data.Length));
        if (data.Length > 0) DeviceTransfer.Upload(src, data.Span);
        int n = await CompressBlockAsync(src, data.Length, dst, options);
        return await DeviceTransfer.DownloadAsync(dst, n);
    }

    /// <summary>Compresses the bytes of <paramref name="data"/> into a new block without a frame (the bytes never enter the .NET heap); the caller disposes the result.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> CompressBlockAsync(TypedArray data, Lz4BlockOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (data.ByteLength > MaxBlockLength) throw new ArgumentOutOfRangeException(nameof(data), $"A block holds {MaxBlockLength} bytes at most.");
        int length = (int)data.ByteLength;
        var src = _stageIn.Ensure(Math.Max(1, length));
        var dst = _stageOut.Ensure(GetMaxCompressedBlockSize(length));
        if (length > 0) DeviceTransfer.Upload(src, data);
        int n = await CompressBlockAsync(src, length, dst, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(dst, n);
    }

    // ------------------------------------------------------------------
    // Kernels
    // ------------------------------------------------------------------

    private static uint Read32(ArrayView<byte> d, int at) =>
        (uint)d[at] | ((uint)d[at + 1] << 8) | ((uint)d[at + 2] << 16) | ((uint)d[at + 3] << 24);

    /// <summary>LZ4_hash4 for byU16 (hash log 13).</summary>
    private static int Hash(ArrayView<byte> d, int at) => (int)((Read32(d, at) * 2654435761u) >> (32 - HashLog));

    /// <summary>Zeroes the wave's hash tables and resets every block's state (thread per table entry).</summary>
    private static void ClearKernel(Index1D i, ArrayView<int> table, ArrayView<int> state)
    {
        table[i] = 0;
        int e = i.X;
        if ((e & (HashSize - 1)) == 0)
        {
            int at = (e >> HashLog) * StateInts;
            for (int k = 0; k < StateInts; k++) state[at + k] = 0;
        }
    }

    /// <summary>
    /// One bounded launch of block waveBase + idx: LZ4_compress_generic_validated (byU16, noDict, limitedOutput,
    /// dstCapacity = size - 1) as a state machine. Positions are relative to the block start.
    /// </summary>
    private static void StepKernel(Index1D idx, ArrayView<byte> data, ArrayView<byte> slots, ArrayView<int> table, ArrayView<int> state,
        ArrayView<int> prm, int waveBase)
    {
        int b = idx.X;
        int sa = b * StateInts;
        int phase = state[sa + SPhase];
        if (phase == PhDone) return;
        int block = waveBase + b;
        int length = prm[PLength];
        int start = block * BlockSize;
        int size = length - start;
        if (size > BlockSize) size = BlockSize;
        int tb = b * HashSize;
        int so = b * SlotBytes;
        int olimit = size - 1;
        int mflimitPlusOne = size - MfLimit + 1;
        int matchlimit = size - LastLiterals;
        int accel = prm[PAccel];

        int ip = state[sa + SIp];
        int anchor = state[sa + SAnchor];
        int op = state[sa + SOp];
        int forwardH = state[sa + SForwardH];
        int forwardIp = state[sa + SForwardIp];
        int step = state[sa + SStep];
        int searchNb = state[sa + SSearchNb];
        int match = state[sa + SMatch];
        int tokenPos = state[sa + STokenPos];
        int token = state[sa + SToken];
        int result = 0;

        if (phase == PhInit)
        {
            anchor = 0;
            op = 0;
            phase = PhLast;
            if (size >= MinLength)
            {
                table[tb + Hash(data, start)] = 0;
                ip = 1;
                forwardH = Hash(data, start + 1);
                phase = PhTop;
            }
        }

        int launchStart = ip;
        bool running = true;
        while (running)
        {
            if (phase == PhTop)
            {
                forwardIp = ip;
                step = 1;
                searchNb = accel << SkipTrigger;
                phase = PhSearch;
            }
            else if (phase == PhSearch)
            {
                // Find a match (byU16: the 64 KB distance limit can never be exceeded).
                bool searching = true;
                while (searching)
                {
                    int h = forwardH;
                    int current = forwardIp;
                    int matchIndex = table[tb + h];
                    ip = forwardIp;
                    forwardIp += step;
                    step = searchNb >> SkipTrigger;
                    searchNb++;
                    bool past = forwardIp > mflimitPlusOne;
                    if (past)
                    {
                        phase = PhLast;
                        searching = false;
                    }
                    else
                    {
                        forwardH = Hash(data, start + forwardIp);
                        table[tb + h] = current;
                        bool same = Read32(data, start + matchIndex) == Read32(data, start + ip);
                        if (same)
                        {
                            match = matchIndex;
                            phase = PhMatch;
                            searching = false;
                        }
                        else if (forwardIp - launchStart >= Budget)
                        {
                            searching = false;
                            running = false;
                        }
                    }
                }
                if (phase == PhMatch)
                {
                    // Catch up.
                    bool back = true;
                    while (back)
                    {
                        bool can = (ip > anchor) & (match > 0);
                        if (can) can = data[start + ip - 1] == data[start + match - 1];
                        if (can) { ip--; match--; }
                        else back = false;
                    }
                    // Literals.
                    int litLength = ip - anchor;
                    tokenPos = op;
                    op++;
                    bool overflow = op + litLength + (2 + 1 + LastLiterals) + litLength / 255 > olimit;
                    if (overflow)
                    {
                        result = -1;
                        phase = PhDone;
                        running = false;
                    }
                    else
                    {
                        if (litLength >= 15)
                        {
                            token = 15 << 4;
                            int len = litLength - 15;
                            while (len >= 255)
                            {
                                slots[so + op] = 255;
                                op++;
                                len -= 255;
                            }
                            slots[so + op] = (byte)len;
                            op++;
                        }
                        else token = litLength << 4;
                        for (int k = 0; k < litLength; k++) slots[so + op + k] = data[start + anchor + k];
                        op += litLength;
                    }
                }
            }
            else if (phase == PhMatch)
            {
                // Offset, match length, then test the next position.
                int distance = ip - match;
                slots[so + op] = (byte)distance;
                slots[so + op + 1] = (byte)(distance >> 8);
                op += 2;
                int matchCode = 0;
                int a = ip + MinMatch, m = match + MinMatch;
                bool counting = a < matchlimit;
                while (counting)
                {
                    if (data[start + a] == data[start + m])
                    {
                        a++;
                        m++;
                        matchCode++;
                        counting = a < matchlimit;
                    }
                    else counting = false;
                }
                ip += matchCode + MinMatch;
                bool overflow = op + (1 + LastLiterals) + (matchCode + 240) / 255 > olimit;
                if (overflow)
                {
                    result = -1;
                    phase = PhDone;
                    running = false;
                }
                else
                {
                    if (matchCode >= 15)
                    {
                        token += 15;
                        matchCode -= 15;
                        while (matchCode >= 255)
                        {
                            slots[so + op] = 255;
                            op++;
                            matchCode -= 255;
                        }
                        slots[so + op] = (byte)matchCode;
                        op++;
                    }
                    else token += matchCode;
                    slots[so + tokenPos] = (byte)token;
                    anchor = ip;
                    if (ip >= mflimitPlusOne) phase = PhLast;
                    else
                    {
                        table[tb + Hash(data, start + ip - 2)] = ip - 2;
                        int h = Hash(data, start + ip);
                        int matchIndex = table[tb + h];
                        table[tb + h] = ip;
                        bool same = Read32(data, start + matchIndex) == Read32(data, start + ip);
                        if (same)
                        {
                            tokenPos = op;
                            token = 0;
                            op++;
                            match = matchIndex;
                        }
                        else
                        {
                            ip++;
                            forwardH = Hash(data, start + ip);
                            phase = PhTop;
                        }
                        if (ip - launchStart >= Budget) running = false;
                    }
                }
            }
            else if (phase == PhLast)
            {
                int lastRun = size - anchor;
                bool overflow = op + lastRun + 1 + (lastRun + 255 - 15) / 255 > olimit;
                if (overflow) result = -1;
                else
                {
                    if (lastRun >= 15)
                    {
                        slots[so + op] = 15 << 4;
                        op++;
                        int acc = lastRun - 15;
                        while (acc >= 255)
                        {
                            slots[so + op] = 255;
                            op++;
                            acc -= 255;
                        }
                        slots[so + op] = (byte)acc;
                        op++;
                    }
                    else
                    {
                        slots[so + op] = (byte)(lastRun << 4);
                        op++;
                    }
                    for (int k = 0; k < lastRun; k++) slots[so + op + k] = data[start + anchor + k];
                    op += lastRun;
                    result = op;
                }
                phase = PhDone;
                running = false;
            }
            else running = false;
        }

        state[sa + SPhase] = phase;
        state[sa + SIp] = ip;
        state[sa + SAnchor] = anchor;
        state[sa + SOp] = op;
        state[sa + SForwardH] = forwardH;
        state[sa + SForwardIp] = forwardIp;
        state[sa + SStep] = step;
        state[sa + SSearchNb] = searchNb;
        state[sa + SMatch] = match;
        state[sa + STokenPos] = tokenPos;
        state[sa + SToken] = token;
        if (phase == PhDone) state[sa + SResult] = result;
    }

    private static int BlockLength(ArrayView<int> prm, int block)
    {
        int size = prm[PLength] - block * BlockSize;
        if (size > BlockSize) size = BlockSize;
        return size;
    }

    /// <summary>Bytes a finished block stores: its compressed size, or its raw size when liblz4 would store it raw (result -1).</summary>
    private static int StoredLength(ArrayView<int> state, int b, int size)
    {
        int r = state[b * StateInts + SResult];
        int stored = size;
        if (r > 0) stored = r;
        return stored;
    }

    /// <summary>One thread: the frame header (magic, FLG, BD, optional content size, header checksum); starts the running position.</summary>
    private static void HeaderKernel(Index1D idx, ArrayView<byte> output, ArrayView<int> prm)
    {
        int flags = prm[PFlags];
        output[0] = 0x04;
        output[1] = 0x22;
        output[2] = 0x4D;
        output[3] = 0x18;
        int flg = 0x40; // version 01
        if ((flags & Lz4Meta.FlagLinked) == 0) flg |= 0x20; // independent blocks
        if ((flags & FlagBlockChecksum) != 0) flg |= 0x10;
        if ((flags & FlagContentSize) != 0) flg |= 0x08;
        if ((flags & FlagContentChecksum) != 0) flg |= 0x04;
        if ((flags & Lz4Meta.FlagDictionaryId) != 0) flg |= 0x01;
        output[4] = (byte)flg;
        output[5] = (byte)(prm[Lz4Meta.BlockId] << 4);
        int p = 6;
        if ((flags & FlagContentSize) != 0)
        {
            int len = prm[PLength];
            output[6] = (byte)len;
            output[7] = (byte)(len >> 8);
            output[8] = (byte)(len >> 16);
            output[9] = (byte)(len >> 24);
            output[10] = 0;
            output[11] = 0;
            output[12] = 0;
            output[13] = 0;
            p = 14;
        }
        if ((flags & Lz4Meta.FlagDictionaryId) != 0)
        {
            int id = prm[Lz4Meta.DictionaryId];
            output[p] = (byte)id;
            output[p + 1] = (byte)(id >> 8);
            output[p + 2] = (byte)(id >> 16);
            output[p + 3] = (byte)(id >> 24);
            p += 4;
        }
        output[p] = (byte)(Xxh32Gpu.Hash(output, 4, p - 4, 0) >> 8);
        p++;
        prm[PHeader] = p;
        prm[PPos] = p;
        if ((flags & FlagContentChecksum) != 0) Xxh32Gpu.Begin(prm, PXxh, 0);
    }

    /// <summary>One thread: output offsets of the wave's blocks after the running position; counts unfinished blocks (a bug guard).</summary>
    private static void LayoutKernel(Index1D idx, ArrayView<int> state, ArrayView<int> offsets, ArrayView<int> prm, int count, int waveBase)
    {
        int pos = prm[PPos];
        int extra = 4;
        if ((prm[PFlags] & FlagBlockChecksum) != 0) extra = 8;
        int unfinished = 0;
        for (int b = 0; b < count; b++)
        {
            offsets[b] = pos;
            if (state[b * StateInts + SPhase] != PhDone) unfinished++;
            pos += extra + StoredLength(state, b, BlockLength(prm, waveBase + b));
        }
        prm[PUnfinished] += unfinished;
        prm[PPos] = pos;
    }

    /// <summary>One thread per slot byte of the wave: the stored bytes of each block after its 4-byte header (compressed from the slot, raw from the input).</summary>
    private static void CopyKernel(Index1D i, ArrayView<byte> data, ArrayView<byte> slots, ArrayView<byte> output, ArrayView<int> state,
        ArrayView<int> offsets, int waveBase)
    {
        int b = i.X / SlotBytes;
        int k = i.X - b * SlotBytes;
        int block = waveBase + b;
        // data is exactly the input (SubView of the input length), so its length bounds the last block.
        int size = data.IntLength - block * BlockSize;
        if (size > BlockSize) size = BlockSize;
        int r = state[b * StateInts + SResult];
        int stored = StoredLength(state, b, size);
        if (k >= stored) return;
        byte v;
        if (r > 0) v = slots[b * SlotBytes + k];
        else v = data[block * BlockSize + k];
        output[offsets[b] + 4 + k] = v;
    }

    /// <summary>One thread per block of the wave: the block header (size, raw flag) and the optional block checksum.</summary>
    private static void BlockHeaderKernel(Index1D idx, ArrayView<byte> output, ArrayView<int> state, ArrayView<int> offsets, ArrayView<int> prm, int waveBase)
    {
        int b = idx.X;
        int size = BlockLength(prm, waveBase + b);
        int r = state[b * StateInts + SResult];
        int stored = StoredLength(state, b, size);
        uint word = (uint)stored;
        if (r <= 0) word |= 0x80000000u;
        int at = offsets[b];
        output[at] = (byte)word;
        output[at + 1] = (byte)(word >> 8);
        output[at + 2] = (byte)(word >> 16);
        output[at + 3] = (byte)(word >> 24);
        if ((prm[PFlags] & FlagBlockChecksum) != 0)
        {
            uint c = Xxh32Gpu.Hash(output, at + 4, stored, 0);
            int ca = at + 4 + stored;
            output[ca] = (byte)c;
            output[ca + 1] = (byte)(c >> 8);
            output[ca + 2] = (byte)(c >> 16);
            output[ca + 3] = (byte)(c >> 24);
        }
    }

    /// <summary>One thread: folds the next ChecksumStripes 16-byte stripes of the input into the content checksum.</summary>
    private static void ContentStripesKernel(Index1D idx, ArrayView<byte> data, ArrayView<int> prm, int doneStripes)
    {
        int total = prm[PLength] / 16;
        int n = total - doneStripes;
        if (n > ChecksumStripes) n = ChecksumStripes;
        if (n > 0) Xxh32Gpu.Stripes(prm, PXxh, data, doneStripes * 16, n);
    }

    /// <summary>One thread: the end mark and the optional content checksum; the frame length into prm[PTotal].</summary>
    private static void TailKernel(Index1D idx, ArrayView<byte> data, ArrayView<byte> output, ArrayView<int> prm)
    {
        int pos = prm[PPos];
        output[pos] = 0;
        output[pos + 1] = 0;
        output[pos + 2] = 0;
        output[pos + 3] = 0;
        pos += 4;
        if ((prm[PFlags] & FlagContentChecksum) != 0)
        {
            int length = prm[PLength];
            int whole = length / 16 * 16;
            uint c = Xxh32Gpu.Finish(prm, PXxh, data, whole, length - whole, 0);
            output[pos] = (byte)c;
            output[pos + 1] = (byte)(c >> 8);
            output[pos + 2] = (byte)(c >> 16);
            output[pos + 3] = (byte)(c >> 24);
            pos += 4;
        }
        prm[PTotal] = pos;
    }

    public void Dispose()
    {
        _prm.Dispose();
        _state.Dispose();
        _table.Dispose();
        _offsets.Dispose();
        _slots.Dispose();
        _empty.Dispose();
        _blockEncoder.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
    }
}
