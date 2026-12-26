// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels that read BMP files (BmpEncodeKernels writes them). Every stage that touches the file bytes or the pixels runs on the accelerator; the host
// only dispatches and reads back the metadata block.
//
// Decode:
//   1. ScanKernel      (1 thread per scan slot)  BITMAPFILEHEADER + DIB header (core / info / V2..V5) + channel masks;
//                                            every thread parses the header and stores only its own slot (a gather,
//                                            so it runs on WebGL, which captures a thread's store only at its own slot).
//   2. AlphaScanKernel (1 thread per AlphaGroup pixels) + AlphaFoldKernel (until one int is left): 16/32-bit images
//                                            with an alpha channel: is any alpha value non-zero? (a reduction into its
//                                            own buffer; each thread stores its own slot.)
//   3. ConvertKernel   (1 thread per pixel)  1/4/8-bit palette, 16/24/32-bit, BITFIELDS masks -> RGBA8, flips
//                                            bottom-up files, skips the row padding.
//      DeepKernel      (1 thread per byte of the output)  the same for 64-bit images (fixed-point linear light), and for Rgba16 output of channels of more than 8 bits.
//      ExtractKernel   (1 thread per byte)   BI_JPEG / BI_PNG: takes the file inside out, for the JPEG or PNG decoder.
//      HuffmanKernel   (1 thread)            OS/2's one-bit images in fax coding (ITU-T T.4, one-dimensional), some rows a launch.
//      RleKernel       (1 thread)            RLE4 / RLE8 / RLE24 are sequential run streams: one thread decodes them straight to
//                                            RGBA8 (palette lookup inline), RleWorkPerLaunch pixels and instructions a launch:
//                                            a launch over a whole file could hold a slow GPU longer than the OS allows.
//
// Channel widths other than 8 bits are expanded by bit replication (a 5-bit v becomes (v << 3) | (v >> 2)), so
// full-scale input maps to 255.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Bmp;

/// <summary>Loads and launches the kernels that read BMP files.</summary>
public sealed class BmpKernels : IDisposable
{
    private readonly Accelerator _accelerator;
    // Loaded lazily by EnsureKernelsAsync (awaited loads; the constructor compiles nothing).
    private Action<Index1D, ArrayView<byte>, int, ArrayView<int>> _scan = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _alphaScan = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _alphaFold = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _convert = null!;
    private Task? _kernelsLoad;

    /// <summary>Pixels (then partial flags) one alpha-scan thread folds.</summary>
    public const int AlphaGroup = 1024;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int> _rle = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _huffman = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _deep = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int> _extract = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _codes, _curve;
    private Task? _huffmanLoad, _deepLoad, _extractLoad;

    /// <summary>Bind to <paramref name="accelerator"/>. Compiles nothing: await <see cref="EnsureKernelsAsync"/> before the first launch.</summary>
    public BmpKernels(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
    }

    /// <summary>Load the kernels once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _scan = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, int, ArrayView<int>>(ScanKernel),
            async () => _alphaScan = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(AlphaScanKernel),
            async () => _alphaFold = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(AlphaFoldKernel),
            async () => _convert = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(ConvertKernel),
            async () => _rle = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>(RleKernel));
    }

    // The rare kinds load with the first file that needs them.
    private Task EnsureAsync(ref Task? load, Func<Task> loadKernel)
    {
        if (load == null || load.IsFaulted || load.IsCanceled) load = KernelLoadBatch.RunAsync(_accelerator, loadKernel);
        return load;
    }

    /// <summary>Parse the file and DIB headers into <paramref name="meta"/>.</summary>
    public void Scan(ArrayView<byte> file, int fileLength, ArrayView<int> meta)
    {
        _scan(BmpMeta.HostWrittenStart, file, fileLength, meta);
    }

    /// <summary>Ints each of the two alpha-scan buffers needs for <paramref name="pixelCount"/> pixels.</summary>
    public static int AlphaBufferInts(int pixelCount) => Math.Max(1, (pixelCount + AlphaGroup - 1) / AlphaGroup);

    /// <summary>
    /// 1 in element 0 of the returned view when any of the <paramref name="pixelCount"/> pixels has a non-zero alpha
    /// value (0 otherwise): partial flags into <paramref name="a"/>, then folds between <paramref name="a"/> and
    /// <paramref name="b"/> (each at least <see cref="AlphaBufferInts"/> ints) until one is left.
    /// </summary>
    public ArrayView<int> AlphaScan(ArrayView<byte> file, ArrayView<int> meta, ArrayView<int> a, ArrayView<int> b, int pixelCount)
    {
        int n = AlphaBufferInts(pixelCount);
        _alphaScan(n, file, meta, a, pixelCount);
        var src = a;
        var dst = b;
        while (n > 1)
        {
            int m = (n + AlphaGroup - 1) / AlphaGroup;
            _alphaFold(m, src, dst, n);
            (src, dst) = (dst, src);
            n = m;
        }
        return src;
    }

    /// <summary>
    /// Convert an uncompressed image to RGBA8 in <paramref name="canvas"/>. <paramref name="alphaSeen"/>[0] = 1 when the
    /// alpha channel is used (from <see cref="AlphaScan"/>; ignored without an alpha channel).
    /// </summary>
    public void Convert(ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, ArrayView<int> alphaSeen, int pixelCount)
    {
        _convert(pixelCount, file, canvas, meta, alphaSeen);
    }

    /// <summary>
    /// Convert an uncompressed image of 16, 32 or 64 bits a pixel to RGBA8, or with <paramref name="wide"/> to RGBA16 (little-endian): for images of 64 bits and channels of more than 8.
    /// </summary>
    public async Task DeepAsync(ArrayView<byte> file, ArrayView<byte> output, ArrayView<int> meta, ArrayView<int> alphaSeen, int pixelCount, bool wide)
    {
        await EnsureAsync(ref _deepLoad, async () => _deep = await _accelerator
            .LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(DeepKernel));
        _curve ??= _accelerator.Allocate1D(BuildLinearToSrgb());
        long bytes = (long)pixelCount * (wide ? 8 : 4);
        _deep(checked((int)bytes), file, output, meta, alphaSeen, _curve.View, wide ? 1 : 0);
    }

    /// <summary>Copy <paramref name="length"/> bytes of <paramref name="file"/> from <paramref name="offset"/> on to the start of <paramref name="output"/>.</summary>
    public async Task ExtractAsync(ArrayView<byte> file, ArrayView<byte> output, int offset, int length)
    {
        await EnsureAsync(ref _extractLoad, async () => _extract = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int>(ExtractKernel));
        _extract((length + 3) & ~3, file, output, offset, length);
    }

    /// <summary>
    /// Decode OS/2's Huffman images (ITU-T T.4, one-dimensional) to RGBA8 in <paramref name="canvas"/> (pre-cleared to 0). Parameters as for <see cref="RleAsync"/>.
    /// </summary>
    public async Task HuffmanAsync(ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, int streamBytes, int pixelCount)
    {
        await EnsureAsync(ref _huffmanLoad, async () => _huffman = await _accelerator
            .LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(HuffmanKernel));
        _codes ??= _accelerator.Allocate1D(BmpHuffman.BuildTable());
        // the kernel's measure of work: a row's pixels, and the bits skipped before it
        int work = RleWorkPerLaunchOverride ?? RleWorkPerLaunch;
        long launches = (streamBytes * 8L + pixelCount) / work + 1;
        var pacer = new LaunchPacer(_accelerator);
        for (long k = 0; k < launches; k++)
        {
            _huffman(1, file, canvas, meta, _codes.View, work);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The pixels and instructions of an RLE stream one launch decodes (it ends with the instruction that reaches this).</summary>
    public const int RleWorkPerLaunch = 16384;

    /// <summary>Tests only: replaces <see cref="RleWorkPerLaunch"/>.</summary>
    internal static int? RleWorkPerLaunchOverride;

    /// <summary>
    /// Decode an RLE4 / RLE8 / RLE24 stream to RGBA8 in <paramref name="canvas"/> (pre-cleared to 0: uncovered pixels stay transparent).
    /// <paramref name="streamBytes"/>: from the pixel data's offset to the end of the file; <paramref name="pixelCount"/>: the image's.
    /// </summary>
    public async Task RleAsync(ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, int streamBytes, int pixelCount)
    {
        // An instruction is two bytes or more, and no pixel is drawn twice (a stream moves only to the right and up): this many launches are enough.
        int work = RleWorkPerLaunchOverride ?? RleWorkPerLaunch;
        long launches = ((streamBytes + 1L) / 2 + pixelCount) / work + 1;
        var pacer = new LaunchPacer(_accelerator);
        for (long k = 0; k < launches; k++)
        {
            _rle(1, file, canvas, meta, work);
            await pacer.LaunchedAsync();
        }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    private static int Le16(ArrayView<byte> f, int p) => f[p] | (f[p + 1] << 8);

    private static int Le32(ArrayView<byte> f, int p) => f[p] | (f[p + 1] << 8) | (f[p + 2] << 16) | (f[p + 3] << 24);

    /// <summary>Expand a <paramref name="bits"/>-wide channel value to 8 bits by bit replication.</summary>
    private static int Expand8(uint v, int bits)
    {
        int r;
        if (bits <= 0)
        {
            r = 0;
        }
        else if (bits >= 8)
        {
            r = (int)(v >> (bits - 8));
        }
        else
        {
            // Repeat the pattern until at least 8 bits are filled, then keep the top 8.
            int acc = 0;
            int filled = 0;
            for (int k = 0; k < 8; k++)
            {
                if (filled < 8)
                {
                    acc = (acc << bits) | (int)v;
                    filled += bits;
                }
            }
            r = (acc >> (filled - 8)) & 0xFF;
        }
        return r;
    }

    private static int Channel(uint raw, int mask, int shift, int bits)
    {
        return Expand8((raw & (uint)mask) >> shift, bits);
    }

    /// <summary>File offset of the first byte of output row <paramref name="y"/> (top row = 0).</summary>
    private static int RowStart(ArrayView<int> meta, int y)
    {
        int row = y;
        if (meta[BmpMeta.TopDown] == 0) row = meta[BmpMeta.AbsHeight] - 1 - y;
        return meta[BmpMeta.OffBits] + row * meta[BmpMeta.Stride];
    }

    private static uint ReadRaw(ArrayView<byte> file, int bpp, int rowStart, int x)
    {
        uint v;
        if (bpp == 16) v = (uint)Le16(file, rowStart + x * 2);
        else v = (uint)Le32(file, rowStart + x * 4);
        return v;
    }

    // ------------------------------------------------------------------
    // 1. Header scan
    // ------------------------------------------------------------------

    /// <summary>
    /// One thread per scan slot (0 .. HostWrittenStart - 1): every thread parses the headers and stores only meta[slot].
    /// The slots it does not own are written by their own threads; slot 23 is 0.
    /// </summary>
    private static void ScanKernel(Index1D index, ArrayView<byte> file, int fileLen, ArrayView<int> meta)
    {
        int err = 0, hs = 0, off = 0, width = 0, height = 0, planes = 0, bpp = 0, comp = 0, imageSize = 0, clrUsed = 0;
        int palOff = 0, maskR = 0, maskG = 0, maskB = 0, maskA = 0, hasMasks = 0;
        int head = 0, resX = 0, resY = 0, csType = 0, profileOff = 0, profileSize = 0;
        // "BA": an array of OS/2 bitmaps. The file header of the first, which is the one for every device, follows; the offsets in it count from the file's start.
        int start = 0;
        if (fileLen >= 16)
        {
            if (((file[0] ^ 0x42) | (file[1] ^ 0x41)) == 0) start = 14;
        }
        if (fileLen < 2)
        {
            err = (int)BmpError.TruncatedHeader;
        }
        else if (((file[start] ^ 0x42) | (file[start + 1] ^ 0x4D)) != 0)
        {
            err = (int)BmpError.BadSignature;
        }
        else if (fileLen < start + 18)
        {
            err = (int)BmpError.TruncatedHeader;
        }

        if (err == 0)
        {
            int dib = start + 14;
            hs = Le32(file, dib);
            // OS/2 2.x: any part of 64 bytes from the first 16 on; what is missing is 0
            bool known = (hs == 12) | ((hs >= 16) & (hs <= 64) & ((hs & 1) == 0)) | (hs == 108) | (hs == 124);
            if (!known)
            {
                err = (int)BmpError.UnsupportedHeader;
            }
            else if (dib + hs > fileLen)
            {
                err = (int)BmpError.TruncatedHeader;
            }
            else
            {
                off = Le32(file, start + 10);
                if (hs == 12)
                {
                    width = Le16(file, dib + 4);
                    height = Le16(file, dib + 6);
                    planes = Le16(file, dib + 8);
                    bpp = Le16(file, dib + 10);
                }
                else
                {
                    width = Le32(file, dib + 4);
                    height = Le32(file, dib + 8);
                    planes = Le16(file, dib + 12);
                    bpp = Le16(file, dib + 14);
                    if (hs >= 20) comp = Le32(file, dib + 16);
                    if (hs >= 24) imageSize = Le32(file, dib + 20);
                    if (hs >= 32)
                    {
                        resX = Le32(file, dib + 24);
                        resY = Le32(file, dib + 28);
                    }
                    if (hs >= 36) clrUsed = Le32(file, dib + 32);
                    if (hs >= 108) csType = Le32(file, dib + 56);
                    if (hs == 124)
                    {
                        profileOff = dib + Le32(file, dib + 112);
                        profileSize = Le32(file, dib + 116);
                    }
                }
                if (off >= 0)
                {
                    if (off <= fileLen - 4) head = Le32(file, off);
                }

                // Channel masks: after a 40-byte header when BITFIELDS / ALPHABITFIELDS, inside V2+ headers. (3 with one bit a pixel is OS/2's Huffman coding.)
                palOff = dib + hs;
                int maskBytes = 0;
                if (hs == 40)
                {
                    if ((comp == 3) & (bpp != 1)) maskBytes = 12;
                    else if (comp == 6) maskBytes = 16;
                    palOff += maskBytes;
                }
                else if (hs == 52)
                {
                    maskBytes = 12;
                }
                else if ((hs == 56) | (hs >= 108))
                {
                    maskBytes = 16;
                }
                if (maskBytes > 0)
                {
                    if (dib + 40 + maskBytes > fileLen)
                    {
                        err = (int)BmpError.TruncatedHeader;
                    }
                    else
                    {
                        maskR = Le32(file, dib + 40);
                        maskG = Le32(file, dib + 44);
                        maskB = Le32(file, dib + 48);
                        if (maskBytes == 16) maskA = Le32(file, dib + 52);
                        hasMasks = 1;
                    }
                }
            }
        }

        int slot = index.X;
        int v = 0;
        if (slot == BmpMeta.Error) v = err;
        else if (slot == BmpMeta.OffBits) v = off;
        else if (slot == BmpMeta.HeaderSize) v = hs;
        else if (slot == BmpMeta.Width) v = width;
        else if (slot == BmpMeta.Height) v = height;
        else if (slot == BmpMeta.Planes) v = planes;
        else if (slot == BmpMeta.Bpp) v = bpp;
        else if (slot == BmpMeta.Compression) v = comp;
        else if (slot == BmpMeta.ImageSize) v = imageSize;
        else if (slot == BmpMeta.ClrUsed) v = clrUsed;
        else if (slot == BmpMeta.PaletteOffset) v = palOff;
        else if (slot == BmpMeta.MaskR) v = maskR;
        else if (slot == BmpMeta.MaskG) v = maskG;
        else if (slot == BmpMeta.MaskB) v = maskB;
        else if (slot == BmpMeta.MaskA) v = maskA;
        else if (slot == BmpMeta.FileLength) v = fileLen;
        else if (slot == BmpMeta.FileHasMasks) v = hasMasks;
        else if (slot == BmpMeta.DataHead) v = head;
        else if (slot == BmpMeta.PixelsPerMetreX) v = resX;
        else if (slot == BmpMeta.PixelsPerMetreY) v = resY;
        else if (slot == BmpMeta.ColorSpaceType) v = csType;
        else if (slot == BmpMeta.ProfileOffset) v = profileOff;
        else if (slot == BmpMeta.ProfileSize) v = profileSize;
        meta[slot] = v;
    }

    // ------------------------------------------------------------------
    // 2. Alpha scan
    // ------------------------------------------------------------------

    /// <summary>Thread t: 1 into partial[t] when any pixel of [t * AlphaGroup, +AlphaGroup) has a non-zero alpha value.</summary>
    private static void AlphaScanKernel(Index1D index, ArrayView<byte> file, ArrayView<int> meta, ArrayView<int> partial, int pixelCount)
    {
        int w = meta[BmpMeta.Width];
        int bpp = meta[BmpMeta.Bpp];
        uint maskA = (uint)meta[BmpMeta.EffMaskA];
        int p0 = index.X * AlphaGroup;
        int p1 = p0 + AlphaGroup;
        if (p1 > pixelCount) p1 = pixelCount;
        int seen = 0;
        for (int i = p0; i < p1; i++)
        {
            int y = i / w;
            int x = i - y * w;
            uint v;
            if (bpp == 64) v = (uint)Le16(file, RowStart(meta, y) + x * 8 + 6);
            else v = ReadRaw(file, bpp, RowStart(meta, y), x) & maskA;
            if (v != 0u) seen = 1;
        }
        partial[index.X] = seen;
    }

    /// <summary>Thread t: the OR of src[t * AlphaGroup, +AlphaGroup) (of <paramref name="n"/>) into dst[t].</summary>
    private static void AlphaFoldKernel(Index1D index, ArrayView<int> src, ArrayView<int> dst, int n)
    {
        int i0 = index.X * AlphaGroup;
        int i1 = i0 + AlphaGroup;
        if (i1 > n) i1 = n;
        int seen = 0;
        for (int i = i0; i < i1; i++) seen |= src[i];
        dst[index.X] = seen;
    }

    // ------------------------------------------------------------------
    // 3. Uncompressed pixels -> RGBA8
    // ------------------------------------------------------------------

    private static void ConvertKernel(Index1D index, ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, ArrayView<int> alphaSeen)
    {
        int w = meta[BmpMeta.Width];
        int bpp = meta[BmpMeta.Bpp];
        int i = index.X;
        int y = i / w;
        int x = i - y * w;
        int rowStart = RowStart(meta, y);

        int r = 0, g = 0, b = 0, a = 255;
        if (bpp <= 8)
        {
            int bitPos = x * bpp;
            int at = rowStart + (bitPos >> 3);
            int shift = 8 - bpp - (bitPos & 7);
            int idx = (file[at] >> shift) & ((1 << bpp) - 1);
            if (idx < meta[BmpMeta.PaletteCount])
            {
                int e = meta[BmpMeta.PaletteOffset] + idx * meta[BmpMeta.EntrySize];
                b = file[e];
                g = file[e + 1];
                r = file[e + 2];
            }
        }
        else if (bpp == 24)
        {
            int at = rowStart + x * 3;
            b = file[at];
            g = file[at + 1];
            r = file[at + 2];
        }
        else
        {
            uint v = ReadRaw(file, bpp, rowStart, x);
            r = Channel(v, meta[BmpMeta.EffMaskR], meta[BmpMeta.ShiftR], meta[BmpMeta.BitsR]);
            g = Channel(v, meta[BmpMeta.EffMaskG], meta[BmpMeta.ShiftG], meta[BmpMeta.BitsG]);
            b = Channel(v, meta[BmpMeta.EffMaskB], meta[BmpMeta.ShiftB], meta[BmpMeta.BitsB]);
            // An alpha channel whose every value is 0 is treated as opaque (browsers do the same: such files
            // come from writers that store a padding byte there).
            bool alpha = (meta[BmpMeta.HasAlphaChannel] != 0) & (alphaSeen[0] != 0);
            if (alpha) a = Channel(v, meta[BmpMeta.EffMaskA], meta[BmpMeta.ShiftA], meta[BmpMeta.BitsA]);
        }

        int o = i * 4;
        canvas[o] = (byte)r;
        canvas[o + 1] = (byte)g;
        canvas[o + 2] = (byte)b;
        canvas[o + 3] = (byte)a;
    }

    // ------------------------------------------------------------------
    // 3b. Channels of more than 8 bits
    // ------------------------------------------------------------------

    /// <summary>A channel value of <paramref name="bits"/> bits as 16 bits: its highest bits, or its bits repeated until they fill 16.</summary>
    private static int Expand16(uint v, int bits)
    {
        uint r = 0;
        if (bits >= 16)
        {
            r = v >> (bits - 16);
        }
        else if (bits > 0)
        {
            uint acc = v << (16 - bits);
            for (int filled = bits; filled < 16; filled += bits) r |= acc >> filled;
            r |= acc;
        }
        return (int)(r & 0xFFFFu);
    }

    /// <summary>
    /// The channels of 64-bit images are fixed-point numbers with 13 bits behind the point, in linear light (GDI+'s PixelFormat64bppARGB): for 0 .. 8192 (= 1) sRGB's value in 16 bits, plus
    /// 65536 * its value in 8 bits.
    /// </summary>
    internal static int[] BuildLinearToSrgb()
    {
        var table = new int[8193];
        for (int i = 0; i < table.Length; i++)
        {
            double x = i / 8192.0, y = x <= 0.0031308 ? x * 12.92 : 1.055 * Math.Pow(x, 1 / 2.4) - 0.055;
            table[i] = (int)Math.Floor(y * 65535 + 0.5) | (int)Math.Floor(y * 255 + 0.5) << 16;
        }
        return table;
    }

    /// <summary>One thread per byte of the output: each finds its channel's value and keeps the byte that is its own.</summary>
    private static void DeepKernel(Index1D index, ArrayView<byte> file, ArrayView<byte> output, ArrayView<int> meta, ArrayView<int> alphaSeen, ArrayView<int> curve, int wide)
    {
        int w = meta[BmpMeta.Width];
        int bpp = meta[BmpMeta.Bpp];
        int sample = index.X >> wide;
        int i = sample >> 2;
        int channel = sample & 3;   // red, green, blue, alpha
        int y = i / w;
        int rowStart = RowStart(meta, y);
        int x = i - y * w;
        int v16, v8;
        if (bpp == 64)
        {
            int at = channel == 3 ? 6 : 4 - 2 * channel;   // stored as blue, green, red, alpha
            int v = (Le16(file, rowStart + x * 8 + at) << 16) >> 16;
            v = IntrinsicMath.Clamp(v, 0, 8192);
            if (channel == 3)
            {
                v16 = (v * 65535 + 4096) >> 13;
                v8 = (v * 255 + 4096) >> 13;
            }
            else
            {
                int both = curve[v];
                v16 = both & 0xFFFF;
                v8 = both >> 16;
            }
        }
        else
        {
            int mask = meta[BmpMeta.EffMaskR + channel];
            int shift = meta[BmpMeta.ShiftR + 2 * channel];
            int bits = meta[BmpMeta.BitsR + 2 * channel];
            v16 = Expand16(((uint)ReadRaw(file, bpp, rowStart, x) & (uint)mask) >> shift, bits);
            v8 = v16 >> 8;
        }
        if (channel == 3)
        {
            bool alpha = (meta[BmpMeta.HasAlphaChannel] != 0) & (alphaSeen[0] != 0);
            if (!alpha)
            {
                v16 = 65535;
                v8 = 255;
            }
        }
        int value = v8;
        if (wide != 0) value = (index.X & 1) == 0 ? v16 & 0xFF : v16 >> 8;
        output[index] = (byte)value;
    }

    /// <summary>Thread i: byte i of the file inside the file (0 behind its end, up to a multiple of four).</summary>
    private static void ExtractKernel(Index1D index, ArrayView<byte> file, ArrayView<byte> output, int offset, int length)
    {
        int v = 0;
        if (index.X < length) v = file[offset + index.X];
        output[index] = (byte)v;
    }

    // ------------------------------------------------------------------
    // 3c. RLE4 / RLE8 / RLE24 and Huffman (sequential)
    // ------------------------------------------------------------------

    /// <summary>Where the colour of palette entry <paramref name="idx"/> is in the file; -1: there is no such entry (black).</summary>
    private static int PaletteAt(ArrayView<int> meta, int idx)
    {
        int at = -1;
        if (idx < meta[BmpMeta.PaletteCount]) at = meta[BmpMeta.PaletteOffset] + idx * meta[BmpMeta.EntrySize];
        return at;
    }

    /// <summary>Draw a pixel with the blue, green and red byte at <paramref name="colour"/> of the file (-1: black).</summary>
    private static void Put(ArrayView<byte> file, ArrayView<byte> canvas, int w, int h, int x, int y, int colour)
    {
        // These images are bottom-up: file row y is output row h - 1 - y.
        int o = ((h - 1 - y) * w + x) * 4;
        int r = 0, g = 0, b = 0;
        if (colour >= 0)
        {
            b = file[colour];
            g = file[colour + 1];
            r = file[colour + 2];
        }
        canvas[o] = (byte)r;
        canvas[o + 1] = (byte)g;
        canvas[o + 2] = (byte)b;
        canvas[o + 3] = 255;
    }

    private static void RleKernel(Index1D _, ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, int workPerLaunch)
    {
        int w = meta[BmpMeta.Width];
        int h = meta[BmpMeta.AbsHeight];
        int end = meta[BmpMeta.FileLength];
        int bits = meta[BmpMeta.RleBits];
        bool wraps = meta[BmpMeta.RleWraps] != 0;
        int pos = meta[BmpMeta.RlePos];
        int x = meta[BmpMeta.RleX];
        int y = meta[BmpMeta.RleY];
        int err = 0;
        int work = 0;
        bool done = meta[BmpMeta.RleDone] != 0;
        // Loop condition as a bool local built with non-short-circuit operators (WebGPU hangs on `a && b`).
        bool go = !done;
        while (go)
        {
            work++;
            if (pos >= end)
            {
                // The stream may end without an end-of-bitmap code.
                done = true;
            }
            else if (pos + 2 > end)
            {
                err = (int)BmpError.RleTruncated;
            }
            else
            {
                int n = file[pos];
                int v = file[pos + 1];
                // The pixels this instruction draws: count of them, their data at from; a run repeats its first bytes, an absolute run has data for each pixel, filled up to 16 bits.
                int count = 0, from = pos + 1, bytes = 0;
                bool each = false;
                pos += 2;
                if (n > 0)
                {
                    count = n;
                    if (bits == 24) pos += 2;
                    if (pos > end) err = (int)BmpError.RleTruncated;
                }
                else if (v == 0)
                {
                    x = 0;
                    y++;
                }
                else if (v == 1)
                {
                    done = true;
                }
                else if (v == 2)
                {
                    if (pos + 2 > end)
                    {
                        err = (int)BmpError.RleTruncated;
                    }
                    else
                    {
                        x += file[pos];
                        y += file[pos + 1];
                        pos += 2;
                    }
                }
                else
                {
                    count = v;
                    from = pos;
                    each = true;
                    bytes = (v * bits + 7) >> 3;
                    if (pos + bytes > end) err = (int)BmpError.RleTruncated;
                    pos += bytes + (bytes & 1);
                }
                if (err != 0) count = 0;
                work += count;
                for (int k = 0; k < count; k++)
                {
                    int colour;
                    if (bits == 24)
                    {
                        colour = from;
                        if (each) colour += k * 3;
                    }
                    else
                    {
                        int at = from;
                        if (each) at += (k * bits) >> 3;
                        int idx = file[at];
                        if (bits == 4) idx = (idx >> (4 - 4 * (k & 1))) & 15;
                        colour = PaletteAt(meta, idx);
                    }
                    if (wraps & (x >= w))
                    {
                        x = 0;
                        y++;
                    }
                    bool inside = (x < w) & (y < h) & (err == 0);
                    if (inside)
                    {
                        Put(file, canvas, w, h, x, y, colour);
                        x++;
                    }
                    else
                    {
                        err = (int)BmpError.RleOutOfBounds;
                    }
                }
            }
            done = done | (err != 0);
            go = (!done) & (work < workPerLaunch);
        }
        meta[BmpMeta.RlePos] = pos;
        meta[BmpMeta.RleX] = x;
        meta[BmpMeta.RleY] = y;
        meta[BmpMeta.RleDone] = done ? 1 : 0;
        if (err != 0) meta[BmpMeta.Error] = err;
    }

    /// <summary>Zero bits and line ends in front of a row beyond which a stream is damaged (nobody fills up more; without a limit a file of zeros would hold the GPU in one launch).</summary>
    private const int MaxHuffmanFill = 65536;

    /// <summary>The next 13 bits (<see cref="BmpHuffman.PeekBits"/>) of a stream, highest first; 0 behind the end of the file.</summary>
    private static int Peek(ArrayView<byte> file, int end, int pos, int bit)
    {
        int v = 0;
        if (pos < end) v = file[pos] << 16;
        if (pos + 1 < end) v |= file[pos + 1] << 8;
        if (pos + 2 < end) v |= file[pos + 2];
        return (v >> (24 - BmpHuffman.PeekBits - bit)) & ((1 << BmpHuffman.PeekBits) - 1);
    }

    /// <summary>
    /// Whole rows until <paramref name="workPerLaunch"/> pixels and skipped bits are reached. Before a row there may be the code for the end of a line (eleven zero bits or more, then a one); two
    /// and more of them behind each other end the picture. A row begins with a white run (palette entry 0), then black (entry 1) and white take turns.
    /// </summary>
    private static void HuffmanKernel(Index1D _, ArrayView<byte> file, ArrayView<byte> canvas, ArrayView<int> meta, ArrayView<int> codes, int workPerLaunch)
    {
        int w = meta[BmpMeta.Width];
        int h = meta[BmpMeta.AbsHeight];
        int end = meta[BmpMeta.FileLength];
        int pos = meta[BmpMeta.RlePos];
        int bit = meta[BmpMeta.RleX];
        int y = meta[BmpMeta.RleY];
        int white = PaletteAt(meta, 0);
        int black = PaletteAt(meta, 1);
        int err = 0;
        int work = 0;
        bool done = meta[BmpMeta.RleDone] != 0;
        bool go = !done;
        while (go)
        {
            int lineEnds = 0, skipped = 0;
            int next = Peek(file, end, pos, bit);
            bool zeros = (next >> (BmpHuffman.PeekBits - 11)) == 0;
            while (zeros)
            {
                // to the bit behind the next one (which the end of the file replaces)
                bool one = false;
                while (!one)
                {
                    one = true;
                    if (pos < end) one = ((file[pos] >> (7 - bit)) & 1) != 0;
                    bit++;
                    pos += bit >> 3;
                    bit &= 7;
                    skipped++;
                    one = one | (skipped > MaxHuffmanFill);
                }
                lineEnds++;
                next = Peek(file, end, pos, bit);
                zeros = (pos < end) & (skipped <= MaxHuffmanFill) & ((next >> (BmpHuffman.PeekBits - 11)) == 0);
            }
            work += skipped;
            if (skipped > MaxHuffmanFill)
            {
                err = (int)BmpError.HuffmanDamaged;
            }
            else if (lineEnds > 1)
            {
                done = true;
            }
            else if (pos >= end)
            {
                err = (int)BmpError.HuffmanTruncated;
            }
            else
            {
                int x = 0, black01 = 0;
                bool row = true;
                while (row)
                {
                    int code = codes[(black01 << BmpHuffman.PeekBits) + Peek(file, end, pos, bit)];
                    int run = code >> 4;
                    bit += code & 15;
                    pos += bit >> 3;
                    bit &= 7;
                    if ((code == 0) | (run > w - x))
                    {
                        err = pos + 2 >= end ? (int)BmpError.HuffmanTruncated : (int)BmpError.HuffmanDamaged;
                        run = 0;
                    }
                    int colour = black01 == 0 ? white : black;
                    for (int k = 0; k < run; k++) Put(file, canvas, w, h, x + k, y, colour);
                    x += run;
                    // a code for 64 pixels and more: the rest of the run follows
                    if (run < 64)
                    {
                        black01 ^= 1;
                        row = x < w;
                    }
                    row = row & (err == 0);
                }
                work += w;
                y++;
                done = y >= h;
            }
            done = done | (err != 0);
            go = (!done) & (work < workPerLaunch);
        }
        meta[BmpMeta.RlePos] = pos;
        meta[BmpMeta.RleX] = bit;
        meta[BmpMeta.RleY] = y;
        meta[BmpMeta.RleDone] = done ? 1 : 0;
        if (err != 0) meta[BmpMeta.Error] = err;
    }

    /// <summary>Release the tables (kernels are owned by the accelerator).</summary>
    public void Dispose()
    {
        _codes?.Dispose();
        _curve?.Dispose();
    }
}
