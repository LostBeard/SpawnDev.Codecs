// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// PNG pictures with zlib's own compression (PngEncodeOptions.Zlib): the scanlines become one zlib stream, written by DeflateEncoderGpu straight to its place in
// the file, in one IDAT or fdAT chunk. What is around it is known once its length is: the host makes those few bytes.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Png;

public sealed partial class PngEncoderGpu
{
    private DeflateEncoderGpu? _deflate;
    private StreamChecksumGpu? _checksum;
    private Task? _zlibLoad;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int> _zlibAround = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int> _zlibCrc = null!;

    private static ReadOnlySpan<byte> EndChunk => new byte[] { 0, 0, 0, 0, (byte)'I', (byte)'E', (byte)'N', (byte)'D', 0xAE, 0x42, 0x60, 0x82 };

    /// <summary>The chunks one picture's data are written in.</summary>
    private static int ChunksOf(long filtered, PngEncodeOptions o) => o.Zlib != null ? 1 : DeflateBlockRunner.BlocksFor((int)Math.Min(filtered, int.MaxValue), o.BlockSize);

    private static void CheckZlib(PngEncodeOptions o)
    {
        if (o.Zlib is not { } z) return;
        z.Validate();
        if (z.Container != DeflateContainer.Zlib) throw new ArgumentException("PNG files have zlib streams, no other container.", nameof(o));
        if (z.Dictionary is { Length: > 0 }) throw new ArgumentException("PNG files have no preset dictionary.", nameof(o));
    }

    private Task EnsureZlibKernelsAsync(DeflateEncodeOptions z)
    {
        var a = _accelerator;
        _deflate ??= new DeflateEncoderGpu(a);
        _checksum ??= new StreamChecksumGpu(a);
        return KernelLoadBatch.TogetherAsync(a, () => _deflate.WarmUpAsync(z), () => _checksum.EnsureKernelsAsync(DeflateContainer.GZip),
            () => KernelLoadBatch.Once(ref _zlibLoad, a,
                async () => _zlibAround = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int>(ZlibAroundKernel),
                async () => _zlibCrc = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int>(ZlibCrcKernel)));
    }

    /// <summary>The scanlines in <see cref="_filtered"/> as the rest of <see cref="EncodePictureAsync"/>. Returns where the file goes on.</summary>
    private async Task<int> WriteZlibAsync(int filteredLength, DeflateEncodeOptions z, byte[] header, ArrayView1D<byte, Stride1D.Dense> output, int start, int sequence, bool last)
    {
        await EnsureZlibKernelsAsync(z);
        int numbered = sequence >= 0 ? PngEncodeKernels.SequenceBytes : 0;
        int type = start + header.Length + 4, dataAt = type + 4 + numbered;
        int n = await _deflate!.EncodeAtAsync(_filtered.View, filteredLength, output, dataAt, z);

        var around = new List<byte>(header);
        void Number(int v)
        {
            for (int s = 24; s >= 0; s -= 8) around.Add((byte)(v >> s));
        }
        Number(numbered + n);
        foreach (char c in sequence >= 0 ? "fdAT" : "IDAT") around.Add((byte)c);
        if (sequence >= 0) Number(sequence);
        int before = around.Count;
        if (last) around.AddRange(EndChunk);
        int crcAt = dataAt + n;
        _header.Ensure(around.Count);
        DeviceTransfer.Upload(_header.View, around.ToArray());
        _zlibAround(around.Count, _header.View, output, start, before, crcAt + 4);
        await _checksum!.RunAsync(DeflateContainer.GZip, output, type, 4 + numbered + n, _meta.View, PngEncMeta.Adler);
        _zlibCrc(1, _meta.View, output, crcAt);
        await _accelerator.SynchronizeAsync();
        return start + around.Count + n + 4;
    }

    /// <summary>A thread for each byte the host made: the first <paramref name="before"/> go to <paramref name="start"/>, the others to <paramref name="behind"/>.</summary>
    private static void ZlibAroundKernel(Index1D i, ArrayView<byte> around, ArrayView<byte> output, int start, int before, int behind)
    {
        int k = i.X;
        output[k < before ? start + k : behind + k - before] = around[k];
    }

    /// <summary>One thread: the chunk's CRC-32.</summary>
    private static void ZlibCrcKernel(Index1D _, ArrayView<int> meta, ArrayView<byte> output, int at)
    {
        uint crc = (uint)meta[PngEncMeta.Adler];
        for (int i = 0; i < 4; i++) output[at + i] = (byte)(crc >> (24 - 8 * i));
    }
}
