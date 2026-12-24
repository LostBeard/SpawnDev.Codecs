// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The checksum of a zlib (Adler-32) or gzip (CRC-32) stream by many threads: each sums a piece, then one puts the pieces together.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Compression;

/// <summary>Adler-32 and CRC-32 of a range of bytes on the accelerator.</summary>
internal sealed class StreamChecksumGpu : IDisposable
{
    /// <summary>Bytes of a piece of an Adler-32, and pieces one launch puts together.</summary>
    private const int AdlerPieceBytes = 4096, AdlerCombine = 8192;
    private const int PiecesPerLaunch = 1 << 15;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<uint> _pieces, _crcTable;
    private bool _hasCrcTable;
    private Task? _adlerLoad, _crcLoad;
    private Action<Index1D, ArrayView<byte>, ArrayView<uint>, int, int, int> _adlerPiece = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>, int, int, int, int> _adlerCombine = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<uint>, int, int, int> _crcPiece = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<uint>, ArrayView<int>, int, int, int> _crcCombine = null!;

    public StreamChecksumGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _pieces = new(accelerator);
        _crcTable = new(accelerator);
    }

    /// <summary>Loads the kernels for a container's checksum.</summary>
    public Task EnsureKernelsAsync(DeflateContainer container)
    {
        var a = _accelerator;
        return container switch
        {
            DeflateContainer.Zlib => KernelLoadBatch.Once(ref _adlerLoad, a,
                async () => _adlerPiece = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<uint>, int, int, int>(AdlerPieceKernel),
                async () => _adlerCombine = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<int>, int, int, int, int>(AdlerCombineKernel)),
            DeflateContainer.GZip => KernelLoadBatch.Once(ref _crcLoad, a,
                async () => _crcPiece = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<uint>, int, int, int>(CrcPieceKernel),
                async () => _crcCombine = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<uint>, ArrayView<int>, int, int, int>(CrcCombineKernel)),
            _ => Task.CompletedTask,
        };
    }

    /// <summary>Writes the checksum of a container for <paramref name="length"/> bytes from <paramref name="start"/> on to <paramref name="result"/>[<paramref name="at"/>]; nothing for raw data.</summary>
    public async Task RunAsync(DeflateContainer container, ArrayView<byte> data, int start, int length, ArrayView<int> result, int at)
    {
        if (container == DeflateContainer.Raw) return;
        await EnsureKernelsAsync(container);
        bool adler = container == DeflateContainer.Zlib;
        int pieces = adler ? (int)(((long)length + AdlerPieceBytes - 1) / AdlerPieceBytes) : Crc32Gpu.PiecesOf(length);
        await _pieces.EnsureDrainedAsync(pieces);
        if (!adler && !_hasCrcTable)
        {
            var table = Crc32Gpu.BuildTableWithShift();
            _crcTable.Ensure(table.Length);
            _crcTable.View.CopyFromCPU(ref table[0], table.Length);
            _hasCrcTable = true;
        }
        for (int first = 0; first < pieces; first += PiecesPerLaunch)
        {
            int n = Math.Min(PiecesPerLaunch, pieces - first);
            if (adler) _adlerPiece(n, data, _pieces.View, start, length, first);
            else _crcPiece(n, data, _pieces.View, _crcTable.View, start, length, first);
            await _pacer.LaunchedAsync();
        }
        int steps = adler ? Math.Max(1, (pieces + AdlerCombine - 1) / AdlerCombine) : Crc32Gpu.CombineSteps(pieces);
        for (int step = 0; step < steps; step++)
        {
            if (adler) _adlerCombine(1, _pieces.View, result, at, length, step * AdlerCombine, Math.Min(AdlerCombine, pieces - step * AdlerCombine));
            else _crcCombine(1, _pieces.View, _crcTable.View, result, at, length, step);
            await _pacer.LaunchedAsync();
        }
    }

    private static void AdlerPieceKernel(Index1D i, ArrayView<byte> data, ArrayView<uint> pieces, int start, int length, int firstPiece)
    {
        int piece = firstPiece + i.X;
        int at = piece * AdlerPieceBytes;
        int n = length - at;
        if (n > AdlerPieceBytes) n = AdlerPieceBytes;
        pieces[piece] = DeflateGpu.AdlerOfRange(data, start + at, n);
    }

    /// <summary>One thread: <paramref name="count"/> pieces from <paramref name="firstPiece"/> on are added to the checksum; the first launch begins it.</summary>
    private static void AdlerCombineKernel(Index1D _, ArrayView<uint> pieces, ArrayView<int> result, int resultAt, int length, int firstPiece, int count)
    {
        const uint Base = 65521;
        uint sum = 1;
        if (firstPiece > 0) sum = (uint)result[resultAt];
        uint a = sum & 0xFFFF, b = sum >> 16;
        for (int k = 0; k < count; k++)
        {
            int piece = firstPiece + k;
            int n = length - piece * AdlerPieceBytes;
            if (n > AdlerPieceBytes) n = AdlerPieceBytes;
            uint p = pieces[piece];
            // a piece was summed from a = 1 and b = 0 on
            b = (b + (p >> 16) + (uint)n * ((a + Base - 1) % Base)) % Base;
            a = (a + (p & 0xFFFF) + Base - 1) % Base;
        }
        result[resultAt] = (int)(b << 16 | a);
    }

    private static void CrcPieceKernel(Index1D i, ArrayView<byte> data, ArrayView<uint> pieces, ArrayView<uint> table, int start, int length, int firstPiece)
        => pieces[firstPiece + i.X] = Crc32Gpu.PieceOfRange(data, start, length, firstPiece + i.X, table);

    private static void CrcCombineKernel(Index1D _, ArrayView<uint> pieces, ArrayView<uint> table, ArrayView<int> result, int resultAt, int length, int step)
    {
        if (Crc32Gpu.CombineStep(pieces, 0, Crc32Gpu.PiecesOf(length), step, table) != 0) result[resultAt] = (int)Crc32Gpu.Finish(pieces[0]);
    }

    public void Dispose()
    {
        _pieces.Dispose();
        _crcTable.Dispose();
    }
}
