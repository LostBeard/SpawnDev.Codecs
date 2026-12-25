// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// JPEG decoder, 100% accelerator-resident. The host is a pure coordinator: it uploads the file (necessary I/O),
// dispatches the JpegKernels chain, and reads back the metadata block (a few hundred ints: dimensions, sampling
// factors, one small row per scan). The entropy-coded bytes, the DCT coefficients, the sample planes and the RGBA
// pixels never touch the host unless the caller asks for managed output.
//
// API shape (same as PngDecoderGpu): three overloads per entry point, all funnelling into the ArrayView1D one.
//   - ArrayView1D : file already on the accelerator, RGBA pixels written into a caller-owned view.
//   - TypedArray  : browser. JS bytes in via CopyFromJS, JS Uint8Array pixels out; nothing enters the .NET heap.
//   - ReadOnlyMemory<byte> : managed. Desktop and small inputs; pixels come back as byte[].
//
// Supported: baseline, extended sequential and progressive JPEG (all scan types: spectral selection and successive
// approximation) with 8 or 12 bits a sample and Huffman or arithmetic coding, lossless JPEG (SOF3) with 2 to 16 bits and
// all seven predictors, restart intervals (independent restart segments decode as parallel GPU threads), every integral
// sampling ratio (4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1, odd and non-MCU-aligned sizes), a height that a DNL marker gives,
// files without Huffman tables (the standard ones apply, as in Motion JPEG), grayscale, YCbCr, RGB (Adobe transform 0 /
// component ids R,G,B), CMYK and YCCK. Hierarchical files, and lossless ones with arithmetic coding, are rejected with a
// specific ImageDecodeException (libjpeg-turbo reads neither).
//
// The output is bit-exact with libjpeg-turbo's defaults as used by Pillow: ISLOW integer IDCT, "fancy" upsampling
// (h2v1 / h1v2 / h2v2 triangle filters, replication for other ratios), libjpeg fixed-point YCbCr -> RGB. Four
// component files are read the way Pillow reads them (inverted CMYK) and converted to RGB with Pillow's formula.
// Samples of more or fewer than 8 bits are decoded at the file's precision and then scaled to the output's range.
//
// Known limits (documented in the tests): coefficients times quantizer values beyond the 16-bit range, which
// libjpeg-turbo's SIMD IDCT truncates, are computed in 32 bits here; no real-world encoder produces them.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Options of <see cref="JpegDecoderGpu"/>.</summary>
public sealed class JpegDecodeOptions
{
    /// <summary>
    /// Apply the EXIF orientation to the pixels (a GPU kernel). The returned <see cref="ImageInfo"/> then reports the
    /// oriented width / height and <see cref="ImageInfo.Orientation"/> 1. Default false: pixels are returned as stored
    /// and <see cref="ImageInfo.Orientation"/> reports the EXIF value.
    /// </summary>
    public bool ApplyOrientation { get; init; }

    /// <summary>
    /// With <see cref="PixelFormat.Rgba16"/>: return the samples as the file has them, 0 to 2^<see cref="ImageInfo.BitDepth"/> - 1
    /// (alpha: the largest value), instead of scaled to 0 to 65535. For 12-bit and lossless files whose numbers are
    /// measurements. Default false.
    /// </summary>
    public bool NativeSamples { get; init; }

    /// <summary>
    /// With <see cref="PixelFormat.Rgba16"/>: decode an 8-bit file with 12 bits a sample, which keeps what the transform says
    /// between two 8-bit steps (smoother shadows once a picture is brightened). <see cref="ImageInfo.BitDepth"/> stays 8;
    /// with <see cref="NativeSamples"/> the samples are 0 to 4095. No effect on lossless files and on <see cref="PixelFormat.Rgba8"/>.
    /// Default false.
    /// </summary>
    public bool HighPrecision { get; init; }
}

/// <summary>JPEG decoder running on an ILGPU accelerator.</summary>
/// <remarks>
/// Not thread-safe: one in-flight decode per instance (the metadata block, Huffman tables and staging buffers are
/// shared across calls).
/// </remarks>
public sealed class JpegDecoderGpu : IDisposable
{
    /// <summary>Blocks one decode dispatch advances per restart segment: bounds a launch (~5 us per block on one GPU thread, 8192 was a 41 ms launch on CUDA).</summary>
    internal const int BlocksPerDispatch = 1024;
    /// <summary>The same for arithmetic-coded files, where a block takes hundreds of decisions at a high quality.</summary>
    internal const int ArithmeticBlocksPerDispatch = 256;
    /// <summary>The same for lossless files: one Huffman code and its bits a sample.</summary>
    internal const int LosslessSamplesPerDispatch = 16384;

    /// <summary>
    /// Bytes of entropy-coded data from which a scan without restart markers is decoded on many threads (<see cref="JpegParallelKernels"/>): below, the rounds and their
    /// readbacks take longer than one thread does. Tests set other values, and the size of the parts.
    /// </summary>
    internal int ParallelFromBytes { get; set; } = 8192;
    internal int? ParallelPartBytes { get; set; }
    /// <summary>Tests and measurements: the scans decoded on many threads, the rounds they took and the most one took, scans that did not settle, files left to one thread.</summary>
    internal (int Scans, int Rounds, int MostRounds, int Unsettled, int Irregular) ParallelFacts;

    private readonly Accelerator _accelerator;
    private readonly JpegKernels _kernels;
    // loaded with the first file that needs them
    private readonly JpegArithmeticKernels _arithmetic;
    private readonly JpegLosslessKernels _lossless;
    private readonly JpegWideKernels _wide;
    private readonly JpegSegmentKernels _segments;
    private readonly JpegParallelKernels _parallel;
    private MemoryBuffer1D<int, Stride1D.Dense>? _segmentTable;

    private readonly MemoryBuffer1D<int, Stride1D.Dense> _meta;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _huffRaw;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _huff;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _consts;

    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;
    private readonly StageBuffer<short> _coef;
    private readonly StageBuffer<byte> _planes;
    private readonly StageBuffer<short> _widePlanes;
    private readonly StageBuffer<int> _stats;
    private readonly StageBuffer<byte> _rgba;
    private readonly StageBuffer<int> _segs;
    private readonly StageBuffer<int> _chunkWork;
    private readonly StageBuffer<int> _state;

    /// <summary>
    /// Compile and load the decoder's kernels, so the first decode does not wait for them. The loads start together
    /// (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile. The few
    /// kernels that only arithmetic-coded, 12-bit and lossless files take are loaded with the first such file.
    /// </summary>
    public Task WarmUpAsync() => Task.WhenAll(_kernels.EnsureKernelsAsync(), _parallel.EnsureKernelsAsync());

    /// <summary>How large a picture may be. Files above it are refused with a <see cref="DecodeLimitException"/> before memory is taken for them; the facts about them stay readable.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>Upload the constants. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public JpegDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new JpegKernels(accelerator);
        _arithmetic = new JpegArithmeticKernels(accelerator);
        _lossless = new JpegLosslessKernels(accelerator);
        _wide = new JpegWideKernels(accelerator);
        _segments = new JpegSegmentKernels(accelerator);
        _parallel = new JpegParallelKernels(accelerator);

        _meta = accelerator.Allocate1D<int>(JpegMeta.Size);
        _huffRaw = accelerator.Allocate1D<int>((long)(JpegMeta.MaxHuffSets + 1) * JpegMeta.RawSetStride);
        _huff = accelerator.Allocate1D<int>(8L * JpegMeta.HuffStride);
        _consts = accelerator.Allocate1D<int>(JpegMeta.KSize);
        _consts.View.CopyFromCPU(BuildConstants());

        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _coef = new StageBuffer<short>(accelerator);
        _planes = new StageBuffer<byte>(accelerator);
        _widePlanes = new StageBuffer<short>(accelerator);
        _stats = new StageBuffer<int>(accelerator);
        _rgba = new StageBuffer<byte>(accelerator);
        _segs = new StageBuffer<int>(accelerator);
        _chunkWork = new StageBuffer<int>(accelerator);
        _state = new StageBuffer<int>(accelerator);
    }

    /// <summary>Zigzag order, the arithmetic decoder's states and the standard Huffman tables (raw form: defined flag, 16 counts, the symbols).</summary>
    private static int[] BuildConstants()
    {
        var c = new int[JpegMeta.KSize];
        JpegTables.ZigZag.CopyTo(c, JpegMeta.KZigZag);
        JpegArithmeticKernels.States.CopyTo(c, JpegMeta.KArith);
        var tables = new[]
        {
            (JpegTables.DcLumBits, JpegTables.DcLumVals), (JpegTables.DcChrBits, JpegTables.DcChrVals),
            (JpegTables.AcLumBits, JpegTables.AcLumVals), (JpegTables.AcChrBits, JpegTables.AcChrVals),
        };
        for (int t = 0; t < tables.Length; t++)
        {
            int o = JpegMeta.KStdHuff + t * JpegMeta.RawTableStride;
            c[o] = 1;
            tables[t].Item1.CopyTo(c, o + 1);
            tables[t].Item2.CopyTo(c, o + 17);
        }
        return c;
    }

    // ------------------------------------------------------------------
    // Layout derived from the scanned header facts (pure metadata arithmetic)
    // ------------------------------------------------------------------

    private sealed class CompLayout
    {
        public int Id, H, V;
        public int DownW, DownH, WidthInBlocks, HeightInBlocks, BlocksPerLine, BlockRows;
        public int UpMode, Hr, Vr;
        public long CoefOffset, PlaneOffset;
        public int BlockPrefix;
    }

    private sealed class ScanInfo
    {
        public int Ns;
        public int[] Comps = new int[4], Tables = new int[4];
        public int Ss, Se, Ah, Al, RestartInterval, RstCount, EcsStart, EcsEnd;
        public long TotalMcus;
        public int SegmentCount;
        public int BlocksPerMcu;
    }

    private sealed class Layout
    {
        public int Width, Height, NumComps, SofType, MaxH, MaxV, ColorSpace, Orientation, Precision;
        public bool EoiSeen, Arithmetic, Wide;
        /// <summary>Side of a data unit in samples: 8, or 1 in a lossless file.</summary>
        public int Unit = 8;
        public bool IsLossless => SofType == 3;
        public CompLayout[] Comps = System.Array.Empty<CompLayout>();
        public ScanInfo[] Scans = System.Array.Empty<ScanInfo>();
        public long TotalCoefs, TotalPlaneBytes;
        public int TotalBlocks, MaxSegments;
        public readonly int[] HostSlots = new int[JpegMeta.Lossless + 4 * JpegMeta.LosslessStride - JpegMeta.HostWrittenStart];

        public ImageInfo ToInfo() => new(
            ImageFormat.Jpeg, Width, Height, false, Precision, 1, Orientation, SofType == 2);
    }

    private static string DescribeError(JpegError error, int detail) => error switch
    {
        JpegError.NotJpeg => "not a JPEG file (missing SOI marker)",
        JpegError.TruncatedHeaders => "file is truncated (it ends inside the headers)",
        JpegError.BadMarker => detail != 0
            ? $"invalid marker structure (marker 0x{detail:X2} is not allowed here)"
            : "invalid marker structure (a segment does not start with 0xFF)",
        JpegError.NoFrame => "no frame header (SOF) before the first scan",
        JpegError.UnsupportedFrame => detail switch
        {
            0xCB => "lossless JPEG with arithmetic coding is not supported",
            0xC5 or 0xC6 or 0xC7 or 0xCD or 0xCE or 0xCF => "hierarchical JPEG is not supported",
            _ => $"unsupported frame type (marker 0x{detail:X2})",
        },
        JpegError.UnsupportedPrecision => $"{detail}-bit sample precision is not supported (8 and 12 bits, 2 to 16 in lossless files)",
        JpegError.BadFrameHeader => detail switch
        {
            1 => "invalid frame header: width is zero",
            2 => "invalid frame header: height is zero and no DNL marker after the first scan gives it",
            3 => "invalid frame header: more than one frame header",
            4 => "invalid frame header: bad component sampling factors or quantization table selector",
            5 => "invalid frame header: duplicate component id",
            _ when detail >= 10 => $"unsupported number of components: {detail - 10} (need 1, 3 or 4)",
            _ => "invalid frame header",
        },
        JpegError.BadQuantTable => "invalid quantization table segment (DQT)",
        JpegError.BadHuffmanTable => "invalid Huffman table (DHT) segment or impossible code lengths",
        JpegError.BadScanHeader => detail switch
        {
            1 => "invalid scan header: component selector not in the frame",
            2 => "invalid scan header: component listed twice",
            3 => "invalid scan header: Huffman table selector out of range",
            4 => "invalid scan header: more than 10 blocks in an MCU",
            5 => "invalid scan header: spectral selection / successive approximation parameters (lossless: predictor and point transform) are invalid",
            6 => "invalid scan header: a component of a lossless file is in more than one scan",
            _ => "invalid scan header (SOS)",
        },
        JpegError.NoImageData => "no scan (SOS) in the file",
        JpegError.EntropyTruncated => "entropy-coded data is truncated (the file ends before the image is complete)",
        JpegError.BadHuffmanCode => "corrupt entropy-coded data (a bit pattern is not a Huffman code of the table)",
        JpegError.BadCoefficientRun => "corrupt entropy-coded data (a coefficient run passes the end of the block)",
        JpegError.BadRestart => "restart markers are missing, extra or out of sequence",
        JpegError.MissingHuffmanTable => $"a scan uses Huffman table slot {detail} that was never defined",
        JpegError.MissingQuantTable => $"a component uses quantization table {detail} that was never defined",
        JpegError.FractionalSampling => "unsupported component sampling (fractional ratio between components)",
        JpegError.TooLarge => "image is too large to decode",
        JpegError.TooManyScans => $"more than {JpegMeta.MaxScans} scans or {JpegMeta.MaxHuffSets} Huffman table sets",
        JpegError.MissingEoi => "file ends without an EOI marker (progressive or arithmetic-coded: what is missing cannot be seen from the data)",
        JpegError.BadArithmeticTable => "invalid arithmetic conditioning (DAC) segment",
        JpegError.BadArithmeticCode => "corrupt entropy-coded data (an arithmetic-coded value or run is impossible)",
        JpegError.BadLosslessRestart => $"the restart interval of a lossless scan ({detail}) is not a whole number of rows",
        JpegError.IncompleteScans => $"component {detail} is not completely covered by the scans",
        _ => error.ToString(),
    };

    private static ImageDecodeException Fail(JpegError error, int detail = 0) =>
        new(ImageFormat.Jpeg, DescribeError(error, detail));

    private static int CeilDiv(int a, int b) => (a + b - 1) / b;

    private static Layout ComputeLayout(int[] m, PixelFormat format, JpegDecodeOptions? options)
    {
        var err = (JpegError)m[JpegMeta.Error];
        if (err != JpegError.None) throw Fail(err, m[JpegMeta.ErrorDetail]);

        var l = new Layout
        {
            Width = m[JpegMeta.Width],
            Height = m[JpegMeta.Height],
            NumComps = m[JpegMeta.NumComps],
            SofType = m[JpegMeta.SofType],
            MaxH = m[JpegMeta.MaxH],
            MaxV = m[JpegMeta.MaxV],
            Orientation = m[JpegMeta.Orientation],
            EoiSeen = m[JpegMeta.EoiSeen] != 0,
            Precision = m[JpegMeta.Precision],
            Arithmetic = m[JpegMeta.Arithmetic] != 0,
        };
        if (l.IsLossless) l.Unit = 1;
        bool raised = l.Precision == 8 && !l.IsLossless && format == PixelFormat.Rgba16 && options?.HighPrecision == true;
        l.Wide = l.IsLossless || l.Precision != 8 || raised;
        if ((long)l.Width * l.Height * ImageInfo.BytesPerPixel(format) > int.MaxValue) throw Fail(JpegError.TooLarge);

        // Colour space (libjpeg jdapimin.c default_decompress_parms).
        int adobe = m[JpegMeta.AdobeSeen];
        int transform = m[JpegMeta.AdobeTransform];
        int id0 = m[JpegMeta.CompIn + JpegMeta.CiId];
        int id1 = m[JpegMeta.CompIn + JpegMeta.CompInStride + JpegMeta.CiId];
        int id2 = m[JpegMeta.CompIn + 2 * JpegMeta.CompInStride + JpegMeta.CiId];
        if (l.NumComps == 1) l.ColorSpace = JpegMeta.ColorGray;
        else if (l.NumComps == 3)
        {
            if (m[JpegMeta.JfifSeen] != 0) l.ColorSpace = JpegMeta.ColorYcc;
            else if (adobe != 0) l.ColorSpace = transform == 0 ? JpegMeta.ColorRgb : JpegMeta.ColorYcc;
            else if (l.IsLossless) l.ColorSpace = JpegMeta.ColorRgb;       // without a marker nothing says it was converted, and that would not be lossless
            else if (id0 == 1 && id1 == 2 && id2 == 3) l.ColorSpace = JpegMeta.ColorYcc;
            else if (id0 == 'R' && id1 == 'G' && id2 == 'B') l.ColorSpace = JpegMeta.ColorRgb;
            else l.ColorSpace = JpegMeta.ColorYcc;
        }
        else
        {
            l.ColorSpace = adobe != 0 && transform == 0 ? JpegMeta.ColorCmyk
                         : adobe != 0 ? JpegMeta.ColorYcck : JpegMeta.ColorCmyk;
        }

        int mcusX = CeilDiv(l.Width, l.Unit * l.MaxH);
        int mcusY = CeilDiv(l.Height, l.Unit * l.MaxV);
        l.Comps = new CompLayout[l.NumComps];
        long coefOffset = 0, planeOffset = 0;
        int blockPrefix = 0;
        for (int c = 0; c < l.NumComps; c++)
        {
            int b = JpegMeta.CompIn + c * JpegMeta.CompInStride;
            var cl = new CompLayout { Id = m[b + JpegMeta.CiId], H = m[b + JpegMeta.CiH], V = m[b + JpegMeta.CiV] };
            cl.DownW = (int)(((long)l.Width * cl.H + l.MaxH - 1) / l.MaxH);
            cl.DownH = (int)(((long)l.Height * cl.V + l.MaxV - 1) / l.MaxV);
            cl.WidthInBlocks = CeilDiv(cl.DownW, l.Unit);
            cl.HeightInBlocks = CeilDiv(cl.DownH, l.Unit);
            cl.BlocksPerLine = mcusX * cl.H;
            cl.BlockRows = mcusY * cl.V;
            cl.CoefOffset = coefOffset;
            cl.PlaneOffset = planeOffset;
            cl.BlockPrefix = blockPrefix;

            // Upsampling method (libjpeg jdsample.c jinit_upsampler, do_fancy_upsampling = true).
            cl.Hr = l.MaxH / cl.H;
            cl.Vr = l.MaxV / cl.V;
            if (cl.H == l.MaxH && cl.V == l.MaxV) cl.UpMode = JpegMeta.UpFull;
            else if (cl.H * 2 == l.MaxH && cl.V == l.MaxV) cl.UpMode = cl.DownW > 2 ? JpegMeta.UpH2V1 : JpegMeta.UpReplicate;
            else if (cl.H == l.MaxH && cl.V * 2 == l.MaxV) cl.UpMode = JpegMeta.UpH1V2;
            else if (cl.H * 2 == l.MaxH && cl.V * 2 == l.MaxV) cl.UpMode = cl.DownW > 2 ? JpegMeta.UpH2V2 : JpegMeta.UpReplicate;
            else if (l.MaxH % cl.H == 0 && l.MaxV % cl.V == 0) cl.UpMode = JpegMeta.UpReplicate;
            else throw Fail(JpegError.FractionalSampling);
            // libjpeg does not filter when a data unit is one sample: a lossless file's subsampled components are repeated.
            if (l.IsLossless && cl.UpMode != JpegMeta.UpFull) cl.UpMode = JpegMeta.UpReplicate;

            coefOffset += (long)cl.BlocksPerLine * cl.BlockRows * l.Unit * l.Unit;
            planeOffset += (long)cl.BlocksPerLine * l.Unit * cl.BlockRows * l.Unit;
            blockPrefix += cl.BlocksPerLine * cl.BlockRows;
            if (coefOffset > int.MaxValue || planeOffset > int.MaxValue) throw Fail(JpegError.TooLarge);
            l.Comps[c] = cl;
        }
        l.TotalCoefs = coefOffset;
        l.TotalPlaneBytes = planeOffset;
        l.TotalBlocks = blockPrefix;

        var hs = l.HostSlots;
        int o = -JpegMeta.HostWrittenStart;
        hs[JpegMeta.OutputFormat + o] = (int)format;
        hs[JpegMeta.ColorSpace + o] = l.ColorSpace;
        hs[JpegMeta.TotalBlocks + o] = l.TotalBlocks;
        hs[JpegMeta.NativeSamples + o] = options?.NativeSamples == true ? 1 : 0;
        hs[JpegMeta.CoefScale + o] = raised ? 16 : 1;
        hs[JpegMeta.PlanePrecision + o] = raised ? 12 : l.Precision;
        bool orient = options?.ApplyOrientation == true && l.Orientation != 1;
        hs[JpegMeta.ApplyOrientation + o] = orient ? l.Orientation : 1;
        for (int c = 0; c < l.NumComps; c++)
        {
            var cl = l.Comps[c];
            int b = JpegMeta.CompLayout + c * JpegMeta.CompLayoutStride + o;
            hs[b + JpegMeta.ClPlaneOffset] = (int)cl.PlaneOffset;
            hs[b + JpegMeta.ClPlaneStride] = cl.BlocksPerLine * l.Unit;
            hs[b + JpegMeta.ClDownW] = cl.DownW;
            hs[b + JpegMeta.ClDownH] = cl.DownH;
            hs[b + JpegMeta.ClUpMode] = cl.UpMode;
            hs[b + JpegMeta.ClHr] = cl.Hr;
            hs[b + JpegMeta.ClVr] = cl.Vr;
            hs[b + JpegMeta.ClBlockPrefix] = cl.BlockPrefix;
            hs[b + JpegMeta.ClBlocksPerLine] = cl.BlocksPerLine;
            hs[b + JpegMeta.ClBlockRows] = cl.BlockRows;
            hs[b + JpegMeta.ClCoefOffset] = (int)cl.CoefOffset;
            hs[b + JpegMeta.ClWidthInBlocks] = cl.WidthInBlocks;
            hs[b + JpegMeta.ClHeightInBlocks] = cl.HeightInBlocks;
            hs[b + JpegMeta.ClH] = cl.H;
            hs[b + JpegMeta.ClV] = cl.V;
        }
        return l;
    }

    /// <summary>Per-scan sizes (MCU count, restart segments) from the scan table; throws on structural problems.</summary>
    private static void ComputeScans(Layout l, int[] scanRows, int scanCount)
    {
        l.Scans = new ScanInfo[scanCount];
        bool[] dcSeen = new bool[l.NumComps];
        bool[] anySeen = new bool[l.NumComps];
        for (int s = 0; s < scanCount; s++)
        {
            int b = s * JpegMeta.ScanStride;
            var si = new ScanInfo
            {
                Ns = scanRows[b + JpegMeta.ScNs],
                Ss = scanRows[b + JpegMeta.ScSs],
                Se = scanRows[b + JpegMeta.ScSe],
                Ah = scanRows[b + JpegMeta.ScAh],
                Al = scanRows[b + JpegMeta.ScAl],
                RestartInterval = scanRows[b + JpegMeta.ScRestartInterval],
                RstCount = scanRows[b + JpegMeta.ScRstCount],
                EcsStart = scanRows[b + JpegMeta.ScEcsStart],
                EcsEnd = scanRows[b + JpegMeta.ScEcsEnd],
            };
            for (int k = 0; k < si.Ns; k++)
            {
                si.Comps[k] = scanRows[b + JpegMeta.ScComp + k];
                si.Tables[k] = scanRows[b + JpegMeta.ScTables + k];
                if (l.IsLossless && anySeen[si.Comps[k]]) throw Fail(JpegError.BadScanHeader, 6);
                anySeen[si.Comps[k]] = true;
                if (l.SofType == 2 && si.Ss == 0 && si.Ah == 0) dcSeen[si.Comps[k]] = true;
            }
            if (si.Ns == 1)
            {
                var cl = l.Comps[si.Comps[0]];
                si.TotalMcus = (long)cl.WidthInBlocks * cl.HeightInBlocks;
                si.BlocksPerMcu = 1;
            }
            else
            {
                si.TotalMcus = (long)CeilDiv(l.Width, l.Unit * l.MaxH) * CeilDiv(l.Height, l.Unit * l.MaxV);
                for (int k = 0; k < si.Ns; k++) si.BlocksPerMcu += l.Comps[si.Comps[k]].H * l.Comps[si.Comps[k]].V;
            }
            // A lossless scan restarts its prediction only between rows.
            int perRow = si.Ns == 1 ? l.Comps[si.Comps[0]].WidthInBlocks : CeilDiv(l.Width, l.Unit * l.MaxH);
            if (l.IsLossless && si.RestartInterval % perRow != 0) throw Fail(JpegError.BadLosslessRestart, si.RestartInterval);
            si.SegmentCount = 1;
            if (si.RestartInterval > 0)
                si.SegmentCount = (int)((si.TotalMcus + si.RestartInterval - 1) / si.RestartInterval);
            if (si.RstCount != si.SegmentCount - 1)
                throw new ImageDecodeException(ImageFormat.Jpeg,
                    $"{DescribeError(JpegError.BadRestart, 0)} (scan {s + 1}: {si.RstCount} restart markers found, " +
                    $"{si.SegmentCount - 1} expected from the restart interval {si.RestartInterval} and {si.TotalMcus} MCUs)");
            // Every Huffman code has a bit at least: a block its DC code and an end of block, a block of a DC scan or a lossless sample one. In a scan of AC coefficients a code and 14 bits pass 32767
            // blocks at most. A scan that is too short for its blocks is refused here, before memory is taken for them. (Arithmetic data have no such bound, and may end early.)
            if (!l.Arithmetic)
            {
                long blocks = si.TotalMcus * si.BlocksPerMcu;
                long bits = l.IsLossless || l.SofType == 2 && si.Ss == 0 ? blocks : l.SofType == 2 ? blocks / 32767 * 15 + (blocks % 32767 > 0 ? 1 : 0) : 2 * blocks;
                if (bits > 8L * (si.EcsEnd - si.EcsStart)) throw Fail(JpegError.EntropyTruncated);
            }
            if (si.SegmentCount > l.MaxSegments) l.MaxSegments = si.SegmentCount;
            l.Scans[s] = si;
            if (l.IsLossless)
            {
                // What the scan says about the prediction of its components, for the kernels that turn the differences into samples.
                for (int k = 0; k < si.Ns; k++)
                {
                    int o = JpegMeta.Lossless + si.Comps[k] * JpegMeta.LosslessStride - JpegMeta.HostWrittenStart;
                    l.HostSlots[o + JpegMeta.LlPredictor] = si.Ss;
                    l.HostSlots[o + JpegMeta.LlShift] = si.Al;
                    l.HostSlots[o + JpegMeta.LlRestartRows] = si.RestartInterval / perRow * (si.Ns == 1 ? 1 : l.Comps[si.Comps[k]].V);
                }
            }
        }
        for (int c = 0; c < l.NumComps; c++)
        {
            if (!anySeen[c]) throw Fail(JpegError.IncompleteScans, l.Comps[c].Id);
            if (l.SofType == 2 && !dcSeen[c]) throw Fail(JpegError.IncompleteScans, l.Comps[c].Id);
        }
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------

    /// <summary>Marker scan; returns the header part of the metadata block.</summary>
    private async Task<int[]> ScanAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, bool headerOnly)
    {
        if (fileLength <= 0 || fileLength > file.Length) throw new ArgumentOutOfRangeException(nameof(fileLength));
        // Kernels load lazily here, where every entry point starts: the constructor compiles nothing.
        await _kernels.EnsureKernelsAsync();
        // Bounded launches: the per-chunk summary (parallel), then the resumable walk until it reports phase 2.
        var summary = _chunkWork.Ensure(JpegKernels.ChunkWorkInts(fileLength));
        _kernels.EcsSummary(file, fileLength, summary);
        _meta.View.SubView(JpegMeta.ScanPhase, 1).MemSetToZero();
        int launches = 1;
        while (true)
        {
            _kernels.ScanMarkers(file, fileLength, _meta.View, _huffRaw.View, _consts.View, headerOnly, summary, launches);
            await _accelerator.SynchronizeAsync();
            var phase = await _meta.View.SubView(JpegMeta.ScanPhase, 1).CopyToHostAsync();
            if (phase[0] == 2) break;
            launches = 8;
        }
        return await _meta.View.SubView(0, JpegMeta.Scans).CopyToHostAsync();
    }

    /// <summary>
    /// Read the facts about a JPEG that is on the accelerator (header scan + a metadata-sized readback; no pixels are
    /// decoded). Use the result to size the output buffer for
    /// <see cref="DecodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, PixelFormat, JpegDecodeOptions?)"/>.
    /// </summary>
    public async Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var meta = await ScanAsync(file, fileLength, headerOnly: true);
        return ComputeLayout(meta, PixelFormat.Rgba8, null).ToInfo();
    }

    /// <summary>
    /// The marker segments of a JPEG that is on the accelerator, by marker and payload, in the file's order: those of <paramref name="markers"/>, or the applications' and
    /// the comments (0xE0 to 0xEF, 0xFE) when it is null. Small blobs, read back; the picture's data stays where it is. Segments behind the first scan count too; damage there
    /// ends the list.
    /// </summary>
    /// <exception cref="ImageDecodeException">Not a JPEG file, or its headers are damaged.</exception>
    public async Task<IReadOnlyList<(byte Marker, byte[] Data)>> ReadSegmentsAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, IReadOnlyCollection<byte>? markers = null)
    {
        if (fileLength <= 0 || fileLength > file.Length) throw new ArgumentOutOfRangeException(nameof(fileLength));
        await _segments.EnsureKernelsAsync();
        var summary = _chunkWork.Ensure(JpegKernels.ChunkWorkInts(fileLength));
        _segments.Summarize(file, fileLength, summary);
        _segmentTable ??= _accelerator.Allocate1D<int>(JpegSegmentKernels.TableInts);
        _segmentTable.View.MemSetToZero();
        var wanted = new List<(byte Marker, int Offset, int Length)>();
        for (int phase = JpegSegmentKernels.Start; phase != JpegSegmentKernels.Finished;)
        {
            _segments.Walk(file, fileLength, summary, _segmentTable.View);
            int[] table = await _segmentTable.View.CopyToHostAsync();
            if (table[JpegSegmentKernels.Error] != 0) throw Fail((JpegError)table[JpegSegmentKernels.Error]);
            phase = table[JpegSegmentKernels.Phase];
            for (int i = 0; i < table[JpegSegmentKernels.Count]; i++)
            {
                int entry = JpegSegmentKernels.Entries + i * JpegSegmentKernels.EntryInts;
                byte marker = (byte)table[entry];
                if (markers?.Contains(marker) ?? marker is (>= 0xE0 and <= 0xEF) or 0xFE) wanted.Add((marker, table[entry + 1], table[entry + 2]));
            }
        }
        var found = new List<(byte, byte[])>();
        for (int i = 0; i < wanted.Count;)
        {
            // neighbours come back together: a colour profile can take 255 segments
            int last = i, at = wanted[i].Offset;
            while (last + 1 < wanted.Count && wanted[last + 1].Offset - wanted[last].Offset - wanted[last].Length <= 65536) last++;
            int length = wanted[last].Offset + wanted[last].Length - at;
            byte[] run = length == 0 ? System.Array.Empty<byte>() : await DeviceTransfer.DownloadAsync(file.SubView(at, length), length);
            for (; i <= last; i++) found.Add((wanted[i].Marker, run.AsSpan(wanted[i].Offset - at, wanted[i].Length).ToArray()));
        }
        return found;
    }

    /// <summary>
    /// The colour profile, EXIF, XMP, Photoshop resources, comments and pixel density of a JPEG that is on the accelerator (small blobs). None of the kernels that
    /// decode pictures is loaded for it, and files whose picture this decoder does not read have readable metadata too.
    /// </summary>
    /// <exception cref="ImageDecodeException">Not a JPEG file, or its headers are damaged.</exception>
    public async Task<JpegMetadata> ReadMetadataAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => JpegMetadata.From(await ReadSegmentsAsync(file, fileLength));

    /// <summary>
    /// Decode a JPEG that is already on the accelerator into a caller-owned pixel view. Only metadata scalars cross to
    /// the host.
    /// </summary>
    /// <param name="file">The JPEG file bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="output">Receives the tightly packed pixels; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <param name="options">Decode options (EXIF orientation), or null for the defaults.</param>
    /// <returns>The facts about the image (oriented dimensions when <see cref="JpegDecodeOptions.ApplyOrientation"/> is set).</returns>
    /// <exception cref="ImageDecodeException">The file is corrupt, truncated or uses an unsupported feature.</exception>
    public async Task<ImageInfo> DecodeAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8,
        JpegDecodeOptions? options = null)
    {
        var (layout, info) = await PrepareAsync(file, fileLength, format, options);
        long outBytes = info.GetPixelBufferSize(format);
        if (output.Length < outBytes)
            throw new ArgumentException($"output must hold {outBytes} bytes for {info.Width}x{info.Height} {format}.", nameof(output));
        await RunPipelineAsync(file, layout, output, format);
        return info;
    }

    private async Task<(Layout, ImageInfo)> PrepareAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, PixelFormat format, JpegDecodeOptions? options)
    {
        var meta = await ScanAsync(file, fileLength, headerOnly: false);
        var layout = ComputeLayout(meta, format, options);
        Limits.CheckPixels("JPEG picture", layout.Width, layout.Height);
        int scanCount = meta[JpegMeta.ScanCount];
        var rows = await _meta.View.SubView(JpegMeta.Scans, (long)scanCount * JpegMeta.ScanStride).CopyToHostAsync();
        ComputeScans(layout, rows, scanCount);
        var info = layout.ToInfo();
        int orient = layout.HostSlots[JpegMeta.ApplyOrientation - JpegMeta.HostWrittenStart];
        if (orient != 1)
            info = info with { Width = orient >= 5 ? info.Height : info.Width, Height = orient >= 5 ? info.Width : info.Height, Orientation = 1 };
        return (layout, info);
    }

    /// <summary>What <see cref="JpegParallelKernels"/> needs to know about each scan; 0 parts: one thread for each restart segment decodes it.</summary>
    private int[] PlanParallel(Layout l)
    {
        const int stride = JpegParallelKernels.PlanStride;
        var plan = new int[l.Scans.Length * stride];
        if (l.Arithmetic) return plan;
        for (int s = 0; s < l.Scans.Length; s++)
        {
            var si = l.Scans[s];
            int bytes = si.EcsEnd - si.EcsStart, p = s * stride;
            long blocks = si.TotalMcus * si.BlocksPerMcu;
            if (si.SegmentCount != 1 || si.Ah != 0 || bytes < ParallelFromBytes || blocks >= 1 << 30) continue;
            int partBytes = ParallelPartBytes ?? JpegParallelKernels.PartBytesFor(bytes);
            bool progressive = l.SofType == 2;
            plan[p + JpegParallelKernels.First] = si.EcsStart;
            plan[p + JpegParallelKernels.End] = si.EcsEnd;
            plan[p + JpegParallelKernels.PartBytes] = partBytes;
            plan[p + JpegParallelKernels.Parts] = Math.Max(1, bytes / partBytes);
            plan[p + JpegParallelKernels.McuBlocks] = si.BlocksPerMcu;
            plan[p + JpegParallelKernels.McusX] = si.Ns == 1 ? l.Comps[si.Comps[0]].WidthInBlocks : CeilDiv(l.Width, l.Unit * l.MaxH);
            plan[p + JpegParallelKernels.TotalBlocks] = (int)blocks;
            // a sequential scan has all coefficients, whatever its header says; in a lossless one a block is a sample, and its one code a DC code
            plan[p + JpegParallelKernels.Ss] = progressive ? si.Ss : 0;
            plan[p + JpegParallelKernels.Se] = progressive ? si.Se : l.IsLossless ? 0 : 63;
            plan[p + JpegParallelKernels.Al] = progressive ? si.Al : 0;
            plan[p + JpegParallelKernels.Runs] = progressive && si.Ss > 0 ? 1 : 0;
            plan[p + JpegParallelKernels.DcSums] = l.IsLossless || progressive && si.Ss > 0 ? 0 : si.Ns;
            int at = p + JpegParallelKernels.Blocks, unit = l.IsLossless ? 1 : 64;
            var tables = new List<int>();
            for (int k = 0; k < si.Ns; k++)
            {
                var c = l.Comps[si.Comps[k]];
                int h = si.Ns == 1 ? 1 : c.H, v = si.Ns == 1 ? 1 : c.V;
                for (int b = 0; b < h * v; b++, at += JpegParallelKernels.BlockInts)
                {
                    plan[at] = (si.Tables[k] >> 4) * JpegMeta.HuffStride;
                    plan[at + 1] = (4 + (si.Tables[k] & 15)) * JpegMeta.HuffStride;
                    plan[at + 2] = (int)c.CoefOffset + (b / h * c.BlocksPerLine + b % h) * unit;
                    plan[at + 3] = v * c.BlocksPerLine * unit;
                    plan[at + 4] = h * unit;
                    // the scan uses only one of the two when it has DC or AC alone
                    tables.Add(l.IsLossless || progressive && si.Ss == 0 ? si.Tables[k] >> 4 : progressive ? si.Tables[k] & 15 : si.Tables[k]);
                }
            }
            int turns = 1;
            while (tables.Count % turns != 0 || Enumerable.Range(turns, tables.Count - turns).Any(i => tables[i] != tables[i - turns])) turns++;
            plan[p + JpegParallelKernels.Turns] = turns;
        }
        return plan;
    }

    private async Task RunPipelineAsync(
        ArrayView1D<byte, Stride1D.Dense> file, Layout layout, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format, bool oneThread = false)
    {
        int[] plan = PlanParallel(layout);
        bool Parallel(int scan) => !oneThread && plan[scan * JpegParallelKernels.PlanStride + JpegParallelKernels.Parts] > 0;
        if (Enumerable.Range(0, layout.Scans.Length).Any(Parallel))
        {
            await _parallel.EnsureKernelsAsync();
            _parallel.Begin(plan);
        }
        if (layout.Arithmetic) await _arithmetic.EnsureKernelsAsync();
        if (layout.IsLossless) await _lossless.EnsureKernelsAsync();
        if (layout.Wide) await _wide.EnsureKernelsAsync();
        // A lossless file's differences become samples where they are: there is no other plane.
        _coef.Ensure(layout.TotalCoefs);
        if (!layout.Wide) _planes.Ensure(layout.TotalPlaneBytes);
        else if (!layout.IsLossless) _widePlanes.Ensure(layout.TotalPlaneBytes);
        _segs.Ensure(2L * layout.MaxSegments);
        _state.Ensure((long)JpegMeta.SegStateStride * layout.MaxSegments);
        if (layout.Arithmetic) _stats.Ensure((long)JpegMeta.ArithStatsStride * Math.Min(layout.MaxSegments, JpegArithmeticKernels.SegmentsPerBatch));
        int orient = layout.HostSlots[JpegMeta.ApplyOrientation - JpegMeta.HostWrittenStart];
        long pixels = (long)layout.Width * layout.Height;
        int bpp = ImageInfo.BytesPerPixel(format);
        var colorTarget = output;
        if (orient != 1) colorTarget = _rgba.Ensure(pixels * bpp);

        // Host-derived layout into the shared metadata block.
        _meta.View.SubView(JpegMeta.HostWrittenStart, layout.HostSlots.Length)
             .CopyFromCPU(ref layout.HostSlots[0], layout.HostSlots.Length);

        _kernels.ClearCoef(_coef.View, (int)layout.TotalCoefs);
        var pacer = new LaunchPacer(_accelerator);
        for (int s = 0; s < layout.Scans.Length; s++)
        {
            var si = layout.Scans[s];
            if (!layout.Arithmetic) _kernels.BuildHuff(_meta.View, _huffRaw.View, _huff.View, s);
            if (Parallel(s))
            {
                int took = await _parallel.DecodeScanAsync(file, _coef.View, _meta.View, _huff.View, _consts.View, plan, s, pacer);
                if (took < 0) ParallelFacts.Unsettled++;
                else
                {
                    ParallelFacts.Scans++;
                    ParallelFacts.Rounds += took;
                    ParallelFacts.MostRounds = Math.Max(ParallelFacts.MostRounds, took);
                    continue;
                }
            }
            _kernels.FindRestarts(file, _meta.View, _segs.View, _chunkWork.Ensure(JpegKernels.ChunkWorkInts(si.EcsEnd - si.EcsStart + JpegKernels.EcsChunk)),
                s, si.SegmentCount, si.EcsStart, si.EcsEnd);
            long perSegment = si.RestartInterval > 0 ? Math.Min(si.RestartInterval, si.TotalMcus) : si.TotalMcus;
            int unitsPerDispatch = layout.IsLossless ? LosslessSamplesPerDispatch : layout.Arithmetic ? ArithmeticBlocksPerDispatch : BlocksPerDispatch;
            int budget = Math.Max(1, unitsPerDispatch / Math.Max(1, si.BlocksPerMcu));
            int rounds = Math.Max(1, (int)((perSegment + budget - 1) / budget));
            int batch = layout.Arithmetic ? JpegArithmeticKernels.SegmentsPerBatch : si.SegmentCount;
            for (int first = 0; first < si.SegmentCount; first += batch)
            {
                int segments = Math.Min(batch, si.SegmentCount - first);
                for (int r = 0; r < rounds; r++)
                {
                    if (layout.Arithmetic)
                        _arithmetic.DecodeScan(si.Ah != 0, file, _coef.View, _meta.View, _segs.View, _consts.View, _state.View, _stats.View, s, first, segments, budget, r);
                    else if (layout.IsLossless)
                        _lossless.DecodeScan(file, _coef.View, _meta.View, _huff.View, _segs.View, _state.View, s, segments, budget, r);
                    else
                        _kernels.DecodeScan(file, _coef.View, _meta.View, _huff.View, _segs.View, _consts.View, _state.View, s, segments, budget, r);
                    await pacer.LaunchedAsync();
                }
            }
        }
        if (layout.IsLossless) await UndifferenceAsync(layout, pacer);
        else if (layout.Wide) _wide.Idct(_coef.View, _widePlanes.View, _meta.View, layout.TotalBlocks);
        else _kernels.Idct(_coef.View, _planes.View, _meta.View, layout.TotalBlocks);
        if (layout.Wide) _wide.ColorConvert(layout.IsLossless ? _coef.View : _widePlanes.View, _meta.View, colorTarget, layout.Width, layout.Width * layout.Height);
        else _kernels.ColorConvert(_planes.View, _meta.View, colorTarget, layout.Width, layout.Width * layout.Height);
        if (orient != 1)
            _kernels.Orient(_rgba.View, output, layout.Width, layout.Height, orient, bpp);
        await _accelerator.SynchronizeAsync();

        var status = await _meta.View.SubView(0, JpegMeta.Irregular + 1).CopyToHostAsync();
        if (status[JpegMeta.Irregular] != 0)
        {
            // Something in a scan that many threads decoded is not as it must be. One thread says what, as it does for small files, and decodes what can be decoded.
            ParallelFacts.Irregular++;
            _meta.View.SubView(JpegMeta.Error, 2).MemSetToZero();
            _meta.View.SubView(JpegMeta.Irregular, 1).MemSetToZero();
            await RunPipelineAsync(file, layout, output, format, oneThread: true);
            return;
        }
        if (status[JpegMeta.Error] != 0) throw Fail((JpegError)status[JpegMeta.Error], status[JpegMeta.ErrorDetail]);
        // Only after the data itself decoded completely: a progressive file without EOI may lack later scans, and an
        // arithmetic decoder supplies zeros for whatever is missing.
        if ((layout.SofType == 2 || layout.Arithmetic) && !layout.EoiSeen) throw Fail(JpegError.MissingEoi);
    }

    /// <summary>The samples of a lossless file from its differences: one launch for each antidiagonal of tiles, over all components.</summary>
    private async Task UndifferenceAsync(Layout layout, LaunchPacer pacer)
    {
        int waves = 0;
        foreach (var c in layout.Comps)
            waves = Math.Max(waves, CeilDiv(c.DownW, JpegLosslessKernels.Tile) + CeilDiv(c.DownH, JpegLosslessKernels.Tile) - 1);
        for (int w = 0; w < waves; w++)
        {
            int tiles = 0;
            foreach (var c in layout.Comps) tiles += JpegLosslessKernels.TilesOfWave(c.DownW, c.DownH, w, out _);
            _lossless.Undifference(_coef.View, _meta.View, w, tiles);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>
    /// Scan + decode into a staging output sized from the scan, for the managed and TypedArray overloads
    /// (one scan, not two). Returns the info; the pixels are in <see cref="_stageOut"/>.
    /// </summary>
    private async Task<ImageInfo> DecodeToStageAsync(int fileLength, PixelFormat format, JpegDecodeOptions? options)
    {
        var (layout, info) = await PrepareAsync(_stageIn.View, fileLength, format, options);
        _stageOut.Ensure(info.GetPixelBufferSize(format));
        await RunPipelineAsync(_stageIn.View, layout, _stageOut.View, format);
        return info;
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>Read the facts about a managed JPEG file (no pixels are decoded).</summary>
    public async Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadInfoAsync(_stageIn.View, file.Length);
    }

    /// <summary>The marker segments of a managed JPEG file by marker and payload: those of <paramref name="markers"/>, or the applications' and the comments.</summary>
    public async Task<IReadOnlyList<(byte Marker, byte[] Data)>> ReadSegmentsAsync(ReadOnlyMemory<byte> file, IReadOnlyCollection<byte>? markers = null)
    {
        StageManaged(file);
        return await ReadSegmentsAsync(_stageIn.View, file.Length, markers);
    }

    /// <summary>The colour profile, EXIF, XMP, Photoshop resources, comments and pixel density of a managed JPEG file.</summary>
    public async Task<JpegMetadata> ReadMetadataAsync(ReadOnlyMemory<byte> file) => JpegMetadata.From(await ReadSegmentsAsync(file));

    /// <summary>
    /// Decode a managed JPEG file. Returns the pixels as a managed array (a terminal CPU sink; in a browser prefer the
    /// <see cref="TypedArray"/> overload).
    /// </summary>
    public async Task<DecodedImage> DecodeAsync(
        ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8, JpegDecodeOptions? options = null)
    {
        StageManaged(file);
        var info = await DecodeToStageAsync(file.Length, format, options);
        var pixels = await DeviceTransfer.DownloadAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImage(info, pixels, format);
    }

    /// <summary>Not async: it holds a span.</summary>
    private void StageManaged(ReadOnlyMemory<byte> file)
    {
        if (file.IsEmpty) throw new ArgumentException("File is empty.", nameof(file));
        _stageIn.Ensure(file.Length);
        DeviceTransfer.Upload(_stageIn.View, file.Span);
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>Read the facts about a JPEG held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> ReadInfoAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadInfoAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>The marker segments of a JPEG held in a JS typed array (browser accelerators only; the payloads are small host arrays).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<IReadOnlyList<(byte Marker, byte[] Data)>> ReadSegmentsAsync(TypedArray file, IReadOnlyCollection<byte>? markers = null)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadSegmentsAsync(_stageIn.View, checked((int)length), markers);
    }

    /// <summary>The colour profile, EXIF, XMP, Photoshop resources, comments and pixel density of a JPEG held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<JpegMetadata> ReadMetadataAsync(TypedArray file) => JpegMetadata.From(await ReadSegmentsAsync(file));

    /// <summary>
    /// Decode a JPEG held in a JS typed array (browser accelerators only). The bytes go to the GPU with
    /// <c>CopyFromJS</c> and the pixels come back as a JS <see cref="Uint8Array"/>; none of it enters the .NET
    /// heap. The caller disposes the result.
    /// </summary>
    /// <exception cref="NotSupportedException">The accelerator is not a browser accelerator.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeAsync(
        TypedArray file, PixelFormat format = PixelFormat.Rgba8, JpegDecodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        var info = await DecodeToStageAsync(checked((int)length), format, options);
        var pixels = await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImageJS(info, pixels, format);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        _meta.Dispose();
        _huffRaw.Dispose();
        _huff.Dispose();
        _consts.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _coef.Dispose();
        _planes.Dispose();
        _widePlanes.Dispose();
        _stats.Dispose();
        _rgba.Dispose();
        _segs.Dispose();
        _chunkWork.Dispose();
        _state.Dispose();
        _segmentTable?.Dispose();
        _parallel.Dispose();
    }
}
