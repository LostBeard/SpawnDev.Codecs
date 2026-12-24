// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BC6H blocks to RGBA16F, exactly as DirectXTex reads them (texconv; scripts/texture/make_bc6h_fixtures.py): every mode, the
// partitions, signed and unsigned; the four reserved modes are black. A pixel is two 32-bit words, red | green << 16 and
// blue | alpha << 16, which is the RGBA16F layout every graphics API uploads; alpha is 1. One thread per pixel, which stores
// its own two words, so it runs on WebGL too.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Texture;

public sealed partial class BcnDecoderGpu
{
    private MemoryBuffer1D<int, Stride1D.Dense>? _halfTable;
    private Action<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<int>, int, int, int>? _decodeHalf;
    private Task? _halfLoad;
    private StageBuffer<uint>? _stageHalf;

    /// <summary>Compile and load the BC6H kernel, awaited: call it early in a browser, before the synchronous <see cref="DecodeHalf"/>.</summary>
    public Task WarmUpHalfAsync()
    {
        if (_decodeHalf != null) return Task.CompletedTask;
        if (_halfLoad == null || _halfLoad.IsFaulted || _halfLoad.IsCanceled)
            _halfLoad = KernelLoadBatch.RunAsync(_accelerator, async () => _decodeHalf =
                await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<int>, int, int, int>(DecodeHalfKernel));
        return _halfLoad;
    }

    private ArrayView<int> HalfTable()
    {
        if (_halfTable == null)
        {
            _halfTable = _accelerator.Allocate1D<int>(Bc6hFormat.TableInts);
            _halfTable.View.CopyFromCPU(Bc6hFormat.BuildTable());
        }
        return _halfTable.View;
    }

    /// <summary>
    /// Queue the decode of BC6H <paramref name="blocks"/> (row-major 4x4 blocks; <see cref="BcnFormat.Bc6hUnsigned"/> or
    /// <see cref="BcnFormat.Bc6hSigned"/>) into <paramref name="rgba16f"/>: width x height pixels of four 16-bit floats, two
    /// words each (red | green &lt;&lt; 16, blue | alpha &lt;&lt; 16), tightly packed. Synchronize before reading it.
    /// </summary>
    public void DecodeHalf(ArrayView1D<byte, Stride1D.Dense> blocks, BcnFormat format, int width, int height, ArrayView1D<uint, Stride1D.Dense> rgba16f)
    {
        ValidateHalf(format, width, height);
        if (blocks.Length < BlocksSize(format, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
        if (rgba16f.Length < 2L * width * height) throw new ArgumentException("rgba16f too short.", nameof(rgba16f));
        var decode = _decodeHalf ??= KernelLoadBatch.Run(_accelerator, () =>
            _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<int>, int, int, int>(DecodeHalfKernel));
        decode(width * height, blocks, rgba16f, HalfTable(), format == BcnFormat.Bc6hSigned ? 1 : 0, width, height);
    }

    /// <summary>Decode BC6H blocks held by the host; returns width x height RGBA16F pixels, 8 bytes each (<c>MemoryMarshal.Cast&lt;byte, Half&gt;</c> reads them).</summary>
    public async Task<byte[]> DecodeHalfAsync(ReadOnlyMemory<byte> blocks, BcnFormat format, int width, int height)
    {
        ValidateHalf(format, width, height);
        long need = BlocksSize(format, width, height);
        if (blocks.Length < need) throw new ArgumentException("blocks too short.", nameof(blocks));
        await WarmUpHalfAsync();
        _stageIn.Ensure(need);
        var output = (_stageHalf ??= new(_accelerator)).Ensure(2L * width * height);
        DeviceTransfer.Upload(_stageIn.View, blocks.Span.Slice(0, (int)need));
        DecodeHalf(_stageIn.View, format, width, height, output);
        uint[] words = await output.SubView(0, 2L * width * height).CopyToHostAsync();
        return System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
    }

    /// <summary>Decode BC6H blocks held in a browser TypedArray; returns the RGBA16F pixels, 8 bytes each.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> DecodeHalfAsync(TypedArray blocks, BcnFormat format, int width, int height)
    {
        ValidateHalf(format, width, height);
        if (blocks.ByteLength < BlocksSize(format, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
        await WarmUpHalfAsync();
        _stageIn.Ensure(blocks.ByteLength);
        var output = (_stageHalf ??= new(_accelerator)).Ensure(2L * width * height);
        DeviceTransfer.Upload(_stageIn.View, blocks);
        DecodeHalf(_stageIn.View, format, width, height, output);
        return await ((ArrayView<uint>)output.SubView(0, 2L * width * height)).CopyToHostUint8ArrayAsync();
    }

    private static void ValidateHalf(BcnFormat format, int width, int height)
    {
        if (format is not (BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned))
            throw new ArgumentOutOfRangeException(nameof(format), "BC6H only: the other formats decode to RGBA8 (Decode).");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if ((long)width * height > int.MaxValue / 8) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
    }

    private static void DecodeHalfKernel(Index1D index, ArrayView<byte> blocks, ArrayView<uint> rgba, ArrayView<int> t, int signedFormat, int width, int height)
    {
        bool signed = signedFormat != 0;
        int x = index % width, y = index / width;
        int at = ((y >> 2) * ((width + 3) >> 2) + (x >> 2)) * 16;
        int p = ((y & 3) << 2) | (x & 3);
        uint w0 = Word(blocks, at), w1 = Word(blocks, at + 4), w2 = Word(blocks, at + 8), w3 = Word(blocks, at + 12);
        uint low = 0, high = 0x3C000000u;   // black, alpha 1
        int code = (int)(w0 & 3u);
        if (code > 1) code = (int)(w0 & 31u);
        int which = t[Bc6hFormat.TCode + code];
        if (which >= 0)
        {
            int mode = t[Bc6hFormat.TMode + which];
            bool two = Bc6hFormat.HasTwoRegions(mode), differences = Bc6hFormat.HasDifferences(mode);
            int bits = Bc6hFormat.BaseBits(mode);
            int partition = two ? (int)((w2 >> 13) & 31u) : 0;   // bits 77 to 81
            int region = two ? (t[Bc6hFormat.TMask + partition] >> p) & 1 : 0;
            int anchor = two ? t[Bc6hFormat.TAnchor + partition] : 0;

            // 16 indices, a bit less for the first pixel of each region.
            int indexBits = two ? 3 : 4;
            int bit = (two ? 82 : 65) + p * indexBits - (p > 0 ? 1 : 0) - (two & (p > anchor) ? 1 : 0);
            int step = Bits(w0, w1, w2, w3, bit, (p == 0) | (two & (p == anchor)) ? indexBits - 1 : indexBits);
            int weight = t[(two ? Bc6hFormat.TWeight3 : Bc6hFormat.TWeight4) + step];

            for (int c = 0; c < 3; c++)
            {
                int first = 0, a = 0, b = 0;
                for (int r = 0; r < Bc6hTables.RunStride; r++)
                {
                    int run = t[Bc6hFormat.TRun + (which * 3 + c) * Bc6hTables.RunStride + r];
                    int v = Bits(w0, w1, w2, w3, (run >> 2) & 127, (run >> 9) & 31) << (run >> 14);
                    int end = run & 3;
                    if (end == 0) first |= v;
                    if (end == region * 2) a |= v;
                    if (end == region * 2 + 1) b |= v;
                }
                int other = Bc6hFormat.OtherBits(mode, c);
                if (signed) first = SignExtend(first, bits);
                if (region == 0) a = first;
                else if (signed | differences) a = SignExtend(a, other);
                if (signed | differences) b = SignExtend(b, other);
                if (differences)
                {
                    int mask = (1 << bits) - 1;
                    if (region != 0) a = (a + first) & mask;
                    b = (b + first) & mask;
                    if (signed)
                    {
                        a = SignExtend(a, bits);
                        b = SignExtend(b, bits);
                    }
                }
                int value = Bc6hFormat.Between(Bc6hFormat.Unquantize(a, bits, signed), Bc6hFormat.Unquantize(b, bits, signed), weight, signed);
                uint half = value < 0 ? 0x8000u | (uint)-value : (uint)value;
                if (c == 0) low = half;
                else if (c == 1) low |= half << 16;
                else high |= half;
            }
        }
        rgba[index * 2] = low;
        rgba[index * 2 + 1] = high;
    }

    private static int SignExtend(int v, int bits) => (v << (32 - bits)) >> (32 - bits);
}
