// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What JpegEncoderGpu works out before it launches anything: the options checked (jcmaster.c's rules), the geometry of the components and
// scans, the header and the scan headers, and the metadata and constants for the kernels. The markers and their order are libjpeg's (jcmarker.c).

using System.Text;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

public sealed partial class JpegEncoderGpu
{
    /// <summary>Worst-case bytes of entropy-coded data per 8x8 block with the Annex K tables (incl. 0xFF stuffing).</summary>
    internal const int MaxBytesPerBlock = 400;

    /// <summary>Worst-case bytes per 8x8 block over ALL scans of an optimized / progressive file (incl. 0xFF stuffing).</summary>
    internal const int OptimizedBytesPerBlock = 560;

    /// <summary>
    /// The same for 12-bit samples, and for arithmetic coding with 8 and 12 bits. The arithmetic coder has no proven bound (what a decision costs depends on
    /// the ones before): its kernel checks the space left for each MCU.
    /// </summary>
    private const int DeepBytesPerBlock = 760, ArithmeticBytesPerBlock = 640, DeepArithmeticBytesPerBlock = 900;

    /// <summary><see cref="JpegEncMeta.SKind"/> of a lossless scan.</summary>
    private const int LosslessKind = 5;

    private sealed class Plan
    {
        public int Width, Height, NumComps, MaxH, MaxV, McusX, McusY, Precision, Smoothing;
        public JpegFileColors Colors;
        public bool Lossless, Progressive, Arithmetic;
        /// <summary>Each scan gets Huffman tables made for it.</summary>
        public bool Optimized;
        /// <summary>One sequential scan with the Annex K tables, which are in the file header: JpegEncoderKernels codes it in one go.</summary>
        public bool OneScan;
        /// <summary>JpegWideEncoderKernels prepares the coefficients (or samples).</summary>
        public bool Wide;
        public long TotalSamples, TotalBlocks, GridBlocks;
        public int BlocksPerGridMcu;
        public readonly int[] H = new int[4], V = new int[4], Wib = new int[4], Hib = new int[4], DsRows = new int[4], BlockPrefix = new int[4];
        public readonly int[] Quant = new int[4], Table = new int[4], Conversion = new int[4], Id = new int[4];
        public readonly long[] PlaneOffset = new long[4], CoefOffset = new long[4];
        /// <summary>Quantization tables in zigzag order.</summary>
        public int[][] QuantTables = [];
        public byte[] Header = [];
        public readonly List<ScanPlan> Scans = [];
    }

    private sealed class ScanPlan
    {
        public int Kind;                 // see JpegEncMeta.SKind
        public int[] Comps = [];
        public int Ss, Se, Ah, Al;
        public int TotalMcus, McusX, BlocksPerMcu, Restart, SegmentCount, PerSegmentMcus, BlockBytes, Slot;
        public int[] Dht = [];
        public byte[] Sos = [];
        public int SosOffset;
        public JpegLosslessScan Lossless;
    }

    private static int CeilDiv(int a, int b) => (a + b - 1) / b;

    private static void Need(bool ok, string message)
    {
        if (!ok) throw new ArgumentOutOfRangeException("options", message);
    }

    private static int BytesPerPixel(JpegEncodeOptions options) => ImageInfo.BytesPerPixel(options.InputFormat);

    // ------------------------------------------------------------------
    // Options and geometry
    // ------------------------------------------------------------------

    private static Plan MakePlan(int width, int height, JpegEncodeOptions o)
    {
        if (width <= 0 || height <= 0 || width > 65535 || height > 65535)
            throw new ArgumentOutOfRangeException(nameof(width), $"JPEG dimensions must be 1..65535 (got {width}x{height}).");
        Need(o.Quality is >= 1 and <= 100 && o.ChromaQuality is null or (>= 1 and <= 100), "Quality must be 1..100.");
        Need(o.RestartInterval is >= 0 and <= 65535, "RestartInterval must be 0..65535.");
        Need(o.RestartRows is >= 0 and <= 65535, "RestartRows must be 0..65535.");
        Need(o.ExifOrientation is >= 1 and <= 8, "ExifOrientation must be 1..8.");
        Need(o.Smoothing is >= 0 and <= 100, "Smoothing must be 0..100.");
        Need(Enum.IsDefined(o.Subsampling), "Unknown subsampling.");
        Need(Enum.IsDefined(o.InputColors) && Enum.IsDefined(o.Colors) && Enum.IsDefined(o.InputFormat) && Enum.IsDefined(o.DensityUnit), "Unknown colours, input format or density unit.");
        Need(o.Density.X is >= 1 and <= 65535 && o.Density.Y is >= 1 and <= 65535, "Density must be 1..65535.");
        if ((long)width * height * BytesPerPixel(o) > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(width), "Image is too large (more than 2^31 bytes of pixels).");

        var script = o.Scans;
        if (script != null)
        {
            Need(script.Count is >= 1 and <= JpegEncMeta.MaxScans, $"A scan script has 1 to {JpegEncMeta.MaxScans} scans.");
            Need(script.All(s => s?.Components is { Count: >= 1 and <= 4 }), "A scan has 1 to 4 components.");
        }
        else if (o.Lossless && o.Progressive)
        {
            throw new ArgumentException("A file is either lossless or progressive.", nameof(o));
        }
        var g = new Plan { Width = width, Height = height, Precision = o.Precision, Smoothing = o.Smoothing, Arithmetic = o.Arithmetic };
        g.Lossless = script != null ? script[0].SpectralStart != 0 && script[0].SpectralEnd == 0 : o.Lossless;
        g.Progressive = !g.Lossless && (script != null ? script[0].SpectralStart != 0 || script[0].SpectralEnd != 63 : o.Progressive);
        if (g.Lossless)
        {
            Need(g.Precision is >= 2 and <= 16, "Precision of a lossless file must be 2..16.");
            if (g.Arithmetic) throw new ArgumentException("Lossless files are Huffman coded here.", nameof(o));
            g.Smoothing = 0;
        }
        else
        {
            Need(g.Precision is 8 or 12, "Precision must be 8 or 12 (2..16 in a lossless file).");
        }
        ChooseColors(g, o);
        ChooseSampling(g, o);
        ChooseQuantization(g, o);

        g.Optimized = !g.Arithmetic && (g.Progressive || g.Lossless || g.Precision != 8 || o.OptimizeHuffman);
        if (g.Arithmetic)
            foreach (var c in new[] { o.LuminanceConditioning, o.ChrominanceConditioning })
                Need(c.DcLower >= 0 && c.DcLower <= c.DcUpper && c.DcUpper <= 15 && c.AcSplit is >= 1 and <= 63, "Arithmetic conditioning: 0 <= L <= U <= 15, Kx 1..63.");

        bool plainRatios = true;
        for (int c = 0; c < g.NumComps; c++)
        {
            int hf = g.MaxH / g.H[c], vf = g.MaxV / g.V[c];
            plainRatios &= ((hf, vf) is (1, 1) or (2, 1) or (2, 2)) && g.Quant[c] <= 1;
        }
        g.Wide = !plainRatios || g.Lossless || g.Precision != 8 || g.Smoothing > 0 || o.InputFormat != PixelFormat.Rgba8 || o.InputColors != JpegInputColors.Rgb
            || g.Colors is not (JpegFileColors.YCbCr or JpegFileColors.Gray);

        AddScans(g, o);
        g.OneScan = g.Scans.Count == 1 && !g.Optimized && !g.Arithmetic;
        FinishScans(g, o);
        g.Header = BuildHeader(g, o);
        return g;
    }

    private static void ChooseColors(Plan g, JpegEncodeOptions o)
    {
        var colors = o.Colors;
        bool gray = o.Subsampling == JpegSubsampling.Gray;
        if (colors == JpegFileColors.Auto)
        {
            colors = o.InputColors switch
            {
                JpegInputColors.Rgb => gray ? JpegFileColors.Gray : g.Lossless ? JpegFileColors.Rgb : JpegFileColors.YCbCr,
                JpegInputColors.YCbCr => gray ? JpegFileColors.Gray : JpegFileColors.YCbCr,
                JpegInputColors.Cmyk => JpegFileColors.Cmyk,
                _ => JpegFileColors.Ycck,
            };
        }
        if (gray && colors != JpegFileColors.Gray) throw new ArgumentException($"JpegSubsampling.Gray does not go with {colors}.", nameof(o));
        int[]? conversion = (o.InputColors, colors) switch
        {
            (JpegInputColors.Rgb, JpegFileColors.Gray) => [1],
            (JpegInputColors.YCbCr, JpegFileColors.Gray) => [0],
            (JpegInputColors.Rgb, JpegFileColors.YCbCr) when !g.Lossless => [1, 2, 3],
            (JpegInputColors.Cmyk, JpegFileColors.Ycck) when !g.Lossless => [1, 2, 3, 0],
            (JpegInputColors.Rgb, JpegFileColors.Rgb) or (JpegInputColors.YCbCr, JpegFileColors.YCbCr) => [0, 0, 0],
            (JpegInputColors.Cmyk, JpegFileColors.Cmyk) or (JpegInputColors.Ycck, JpegFileColors.Ycck) => [0, 0, 0, 0],
            _ => null,
        };
        if (conversion == null)
            throw new ArgumentException($"{o.InputColors} input cannot be stored as {colors}{(g.Lossless ? " in a lossless file, which keeps the colours it is given" : "")}.", nameof(o));
        g.Colors = colors;
        g.NumComps = conversion.Length;
        conversion.CopyTo(g.Conversion, 0);
        string ids = colors switch { JpegFileColors.Rgb => "RGB", JpegFileColors.Cmyk => "CMYK", _ => "\x1\x2\x3\x4" };
        for (int c = 0; c < g.NumComps; c++)
        {
            g.Id[c] = ids[c];
            g.Table[c] = IsChroma(g, c) ? 1 : 0;
        }
    }

    private static bool IsChroma(Plan g, int c) => (c is 1 or 2) && (g.Colors is JpegFileColors.YCbCr or JpegFileColors.Ycck);

    private static void ChooseSampling(Plan g, JpegEncodeOptions o)
    {
        var (h, v) = o.Subsampling switch
        {
            JpegSubsampling.Yuv422 => (2, 1),
            JpegSubsampling.Yuv420 => (2, 2),
            JpegSubsampling.Yuv440 => (1, 2),
            JpegSubsampling.Yuv411 => (4, 1),
            JpegSubsampling.Yuv441 => (1, 4),
            JpegSubsampling.Yuv410 => (4, 2),
            _ => (1, 1),
        };
        if (g.Lossless || g.Colors is not (JpegFileColors.YCbCr or JpegFileColors.Ycck)) (h, v) = (1, 1);
        for (int c = 0; c < g.NumComps; c++) (g.H[c], g.V[c]) = IsChroma(g, c) ? (1, 1) : (h, v);
        if (o.SamplingFactors is { } own)
        {
            Need(own.Count == g.NumComps, $"SamplingFactors must have {g.NumComps} entries, one for each component.");
            for (int c = 0; c < g.NumComps; c++)
            {
                Need(own[c].Horizontal is >= 1 and <= 4 && own[c].Vertical is >= 1 and <= 4, "Sampling factors must be 1..4.");
                (g.H[c], g.V[c]) = own[c];
            }
        }
        g.MaxH = g.H.Max();
        g.MaxV = g.V.Max();
        for (int c = 0; c < g.NumComps; c++)
        {
            Need(g.MaxH % g.H[c] == 0 && g.MaxV % g.V[c] == 0, "Each sampling factor has to divide the largest one.");
            Need(!g.Lossless || (g.H[c] == 1 && g.V[c] == 1), "The components of a lossless file keep every sample.");
        }

        int unit = g.Lossless ? 1 : 8;
        g.McusX = CeilDiv(g.Width, unit * g.MaxH);
        g.McusY = CeilDiv(g.Height, unit * g.MaxV);
        // a smoothing downsampler looks at the rows around: libjpeg then prepares the rows below the picture like all others
        bool context = false;
        for (int c = 0; c < g.NumComps; c++) context |= g.Smoothing > 0 && ((g.MaxH / g.H[c], g.MaxV / g.V[c]) is (1, 1) or (2, 2));
        long planes = 0, coefs = 0;
        int blocks = 0;
        for (int c = 0; c < g.NumComps; c++)
        {
            g.Wib[c] = CeilDiv(CeilDiv(g.Width, g.MaxH / g.H[c]), unit);
            g.Hib[c] = CeilDiv(CeilDiv(g.Height, g.MaxV / g.V[c]), unit);
            int rows = g.Hib[c] * unit;
            g.DsRows[c] = context ? rows : Math.Min(rows, CeilDiv(g.Height, g.MaxV) * g.V[c]);
            g.PlaneOffset[c] = planes;
            g.CoefOffset[c] = coefs;
            g.BlockPrefix[c] = blocks;
            planes += (long)g.Wib[c] * unit * rows;
            coefs += (long)g.Wib[c] * g.Hib[c] * 64;
            blocks += g.Wib[c] * g.Hib[c];
            g.BlocksPerGridMcu += g.H[c] * g.V[c];
        }
        if (g.NumComps == 1) g.BlocksPerGridMcu = 1;
        g.GridBlocks = g.NumComps == 1 ? (long)g.Wib[0] * g.Hib[0] : (long)g.McusX * g.McusY * g.BlocksPerGridMcu;
        g.TotalSamples = planes;
        g.TotalBlocks = blocks;
        if (planes > int.MaxValue) throw new ArgumentOutOfRangeException("width", "Image is too large for the encoder buffers.");
    }

    private static void ChooseQuantization(Plan g, JpegEncodeOptions o)
    {
        if (o.QuantTables is { } own)
        {
            Need(own.Count is >= 1 and <= 4 && own.All(t => t is { Count: 64 } && t.All(v => v is >= 1 and <= 32767)), "QuantTables: 1 to 4 tables of 64 steps from 1 to 32767.");
            g.QuantTables = own.Select(JpegQuantTables.ZigZag).ToArray();
        }
        else
        {
            int maximum = o.BaselineQuantTables ? 255 : 32767;
            g.QuantTables =
            [
                JpegQuantTables.Scaled(JpegTables.StdLuminanceQuant, o.Quality, maximum),
                JpegQuantTables.Scaled(JpegTables.StdChrominanceQuant, o.ChromaQuality ?? o.Quality, maximum),
            ];
        }
        for (int c = 0; c < g.NumComps; c++) g.Quant[c] = IsChroma(g, c) ? Math.Min(1, g.QuantTables.Length - 1) : 0;
        if (o.QuantSlots is { } slots)
        {
            Need(slots.Count == g.NumComps && slots.All(s => s >= 0 && s < g.QuantTables.Length), $"QuantSlots must name one of the {g.QuantTables.Length} tables for each of the {g.NumComps} components.");
            for (int c = 0; c < g.NumComps; c++) g.Quant[c] = slots[c];
        }
    }

    // ------------------------------------------------------------------
    // Scans (jcparam.c jpeg_simple_progression, jcmaster.c validate_script and per_scan_setup)
    // ------------------------------------------------------------------

    private static void AddScans(Plan g, JpegEncodeOptions o)
    {
        int n = g.NumComps;
        int[] all = Enumerable.Range(0, n).ToArray();
        void Add(int[] comps, int ss, int se, int ah, int al) => g.Scans.Add(new ScanPlan { Comps = comps, Ss = ss, Se = se, Ah = ah, Al = al });
        void AddEach(int ss, int se, int ah, int al)
        {
            foreach (int c in all) Add([c], ss, se, ah, al);
        }
        if (o.Scans != null)
        {
            foreach (var s in o.Scans) Add(s.Components.ToArray(), s.SpectralStart, s.SpectralEnd, s.SuccessiveHigh, s.SuccessiveLow);
            CheckScript(g);
        }
        else if (g.Lossless)
        {
            Need(o.Predictor is >= 1 and <= 7, "Predictor must be 1..7.");
            Need(o.PointTransform >= 0 && o.PointTransform < g.Precision, "PointTransform must be 0..Precision - 1.");
            Add(all, o.Predictor, 0, 0, o.PointTransform);
        }
        else if (!g.Progressive)
        {
            Add(all, 0, 63, 0, 0);
        }
        else if (g.Colors == JpegFileColors.YCbCr)
        {
            // luminance first and refined sooner than chroma
            Add(all, 0, 0, 0, 1);
            Add([0], 1, 5, 0, 2);
            Add([2], 1, 63, 0, 1);
            Add([1], 1, 63, 0, 1);
            Add([0], 6, 63, 0, 2);
            Add([0], 1, 63, 2, 1);
            Add(all, 0, 0, 1, 0);
            Add([2], 1, 63, 1, 0);
            Add([1], 1, 63, 1, 0);
            Add([0], 1, 63, 1, 0);
        }
        else
        {
            Add(all, 0, 0, 0, 1);
            AddEach(1, 5, 0, 2);
            AddEach(6, 63, 0, 2);
            AddEach(1, 63, 2, 1);
            Add(all, 0, 0, 1, 0);
            AddEach(1, 63, 1, 0);
        }
    }

    private static void CheckScript(Plan g)
    {
        var lastBit = new int[g.NumComps, 64];       // of each coefficient: the lowest bit sent, -1 before its first scan
        for (int c = 0; c < g.NumComps; c++)
            for (int k = 0; k < 64; k++) lastBit[c, k] = -1;
        int deepest = g.Precision == 12 ? 13 : 10;
        for (int i = 0; i < g.Scans.Count; i++)
        {
            var s = g.Scans[i];
            void Check(bool ok, string message)
            {
                if (!ok) throw new ArgumentException($"Scan {i + 1} of the script: {message}", "options");
            }
            for (int j = 0; j < s.Comps.Length; j++)
            {
                Check(s.Comps[j] >= 0 && s.Comps[j] < g.NumComps, $"the file has {g.NumComps} components.");
                Check(j == 0 || s.Comps[j] > s.Comps[j - 1], "the components have to ascend.");
            }
            if (g.Progressive)
            {
                Check(s.Ss is >= 0 and <= 63 && s.Se >= s.Ss && s.Se <= 63 && s.Ah >= 0 && s.Ah <= deepest && s.Al >= 0 && s.Al <= deepest, "a band is within 0..63, a bit within 0.." + deepest + ".");
                Check(s.Ss == 0 ? s.Se == 0 : s.Comps.Length == 1, "DC values have scans of their own, and AC bands one component.");
                foreach (int c in s.Comps)
                {
                    Check(s.Ss == 0 || lastBit[c, 0] >= 0, "AC values come after the DC values.");
                    for (int k = s.Ss; k <= s.Se; k++)
                    {
                        Check(lastBit[c, k] < 0 ? s.Ah == 0 : s.Ah == lastBit[c, k] && s.Al == s.Ah - 1, "the first scan of a band has 0 as SuccessiveHigh, each later one the bit before and one less.");
                        lastBit[c, k] = s.Al;
                    }
                }
            }
            else
            {
                if (g.Lossless) Check(s.Ss is >= 1 and <= 7 && s.Se == 0 && s.Ah == 0 && s.Al >= 0 && s.Al < g.Precision, "lossless: predictor 1..7, 0, 0, point transform 0..Precision - 1.");
                else Check(s.Ss == 0 && s.Se == 63 && s.Ah == 0 && s.Al == 0, "sequential: 0, 63, 0, 0.");
                foreach (int c in s.Comps)
                {
                    Check(lastBit[c, 0] < 0, $"component {c} is there already.");
                    lastBit[c, 0] = 0;
                }
            }
        }
        for (int c = 0; c < g.NumComps; c++)
            if (lastBit[c, 0] < 0) throw new ArgumentException($"The scan script leaves component {c} out.", "options");
    }

    private static void FinishScans(Plan g, JpegEncodeOptions o)
    {
        int sosOffset = 0, lastRestart = 0;
        var sent = new HashSet<int>();
        foreach (var sc in g.Scans)
        {
            sc.Kind = g.Lossless ? LosslessKind : !g.Progressive ? 0 : (sc.Ss == 0 ? 1 : 3) + (sc.Ah == 0 ? 0 : 1);
            // the blocks of a scan with one component are not grouped
            long mcus;
            if (sc.Comps.Length == 1)
            {
                sc.McusX = g.Wib[sc.Comps[0]];
                mcus = (long)sc.McusX * g.Hib[sc.Comps[0]];
                sc.BlocksPerMcu = 1;
            }
            else
            {
                sc.McusX = g.McusX;
                mcus = (long)g.McusX * g.McusY;
                sc.BlocksPerMcu = sc.Comps.Sum(c => g.H[c] * g.V[c]);
                Need(sc.BlocksPerMcu <= 10, $"A scan of several components takes at most 10 blocks an MCU, these sampling factors need {sc.BlocksPerMcu}: use smaller ones, or a scan for each component.");
            }
            sc.TotalMcus = (int)mcus;
            sc.Restart = o.RestartInterval;
            if (o.RestartRows > 0)
            {
                // (a lossless file restarts at whole rows)
                sc.Restart = g.Lossless ? Math.Min(o.RestartRows, 65535 / sc.McusX) * sc.McusX : (int)Math.Min((long)o.RestartRows * sc.McusX, 65535);
            }
            Need(!g.Lossless || sc.Restart % sc.McusX == 0, $"RestartInterval of a lossless file must be a multiple of the width ({g.Width}).");
            sc.SegmentCount = sc.Restart > 0 ? CeilDiv(sc.TotalMcus, sc.Restart) : 1;
            sc.PerSegmentMcus = sc.Restart > 0 ? Math.Min(sc.Restart, sc.TotalMcus) : sc.TotalMcus;
            if (g.Lossless)
            {
                int interval = sc.Restart > 0 ? sc.Restart : sc.TotalMcus, chunks = CeilDiv(Math.Min(interval, sc.TotalMcus), JpegLosslessEncoderKernels.ChunkMcus);
                sc.Lossless = new JpegLosslessScan
                {
                    Scan = g.Scans.IndexOf(sc), Components = sc.Comps.Length, Width = g.Width, Mcus = sc.TotalMcus, Interval = interval, RestartRows = interval / g.Width,
                    Tables = sc.Comps.Select((c, i) => g.Table[c] << i).Sum(), Segments = sc.SegmentCount, ChunksPerSegment = chunks,
                    GroupsPerSegment = JpegLosslessEncoderKernels.GroupsOf(chunks), Predictor = sc.Ss, PointTransform = sc.Al, Middle = 1 << (g.Precision - sc.Al - 1),
                };
            }
            else
            {
                int band = sc.Se - sc.Ss + 1;
                sc.BlockBytes = g.OneScan ? MaxBytesPerBlock : g.Arithmetic && g.Precision == 12 ? 11 * band + 64 : g.Arithmetic || g.Precision == 12 ? 8 * band + 64 : 7 * band + 48;
                long slot = (long)sc.PerSegmentMcus * sc.BlocksPerMcu * sc.BlockBytes + 16;
                if (slot * sc.SegmentCount > int.MaxValue) throw new ArgumentOutOfRangeException("width", "Image is too large for the encoder buffers.");
                sc.Slot = (int)slot;
            }

            // Huffman tables ahead of the scan (0 DC0, 1 DC1, 2 AC0, 3 AC1), in libjpeg's order; the Annex K tables only once
            if (!g.Arithmetic && !g.OneScan)
            {
                var dht = new List<int>();
                foreach (int c in sc.Comps)
                {
                    if ((sc.Ss == 0 && sc.Ah == 0) || g.Lossless) dht.Add(g.Table[c]);
                    if (sc.Se != 0) dht.Add(2 + g.Table[c]);
                }
                sc.Dht = dht.Distinct().Where(t => g.Optimized || sent.Add(t)).ToArray();
            }
            sc.Sos = BuildScanHeader(g, o, sc, ref lastRestart);
            sc.SosOffset = sosOffset;
            sosOffset += sc.Sos.Length;
        }
    }

    private static byte[] BuildScanHeader(Plan g, JpegEncodeOptions o, ScanPlan sc, ref int lastRestart)
    {
        var blob = new List<byte>();
        bool dc = (sc.Ss == 0 && sc.Ah == 0) || g.Lossless;
        if (g.Arithmetic)
        {
            var p = new List<byte>();
            for (int t = 0; t < 2; t++)
            {
                if (!sc.Comps.Any(c => g.Table[c] == t)) continue;
                var c = t == 0 ? o.LuminanceConditioning : o.ChrominanceConditioning;
                if (dc) p.AddRange([(byte)t, (byte)(c.DcLower | c.DcUpper << 4)]);
                if (sc.Se != 0) p.AddRange([(byte)(0x10 | t), (byte)c.AcSplit]);
            }
            if (p.Count > 0) Segment(blob, 0xCC, p.ToArray());
        }
        if (sc.Restart != lastRestart) Segment(blob, 0xDD, [(byte)(sc.Restart >> 8), (byte)sc.Restart]);
        lastRestart = sc.Restart;
        var sos = new List<byte> { (byte)sc.Comps.Length };
        foreach (int c in sc.Comps)
        {
            sos.Add((byte)g.Id[c]);
            sos.Add((byte)((dc ? g.Table[c] : 0) << 4 | (sc.Se != 0 ? g.Table[c] : 0)));
        }
        sos.AddRange([(byte)sc.Ss, (byte)sc.Se, (byte)(sc.Ah << 4 | sc.Al)]);
        Segment(blob, 0xDA, sos.ToArray());
        return blob.ToArray();
    }

    /// <summary>
    /// Upper bound of the encoded size in bytes for an image of this size and these options: the output view given
    /// to <see cref="EncodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, ArrayView1D{byte, Stride1D.Dense}, JpegEncodeOptions?)"/>
    /// must hold at least this many bytes.
    /// </summary>
    public static int GetMaxEncodedSize(int width, int height, JpegEncodeOptions? options = null) => MaxEncodedSize(MakePlan(width, height, options ?? new JpegEncodeOptions()));

    private static int MaxEncodedSize(Plan g)
    {
        long total;
        if (g.OneScan)
        {
            var sc = g.Scans[0];
            total = g.Header.Length + 2 + (sc.SegmentCount == 1 ? sc.Slot : (long)sc.SegmentCount * sc.Slot + 2L * sc.SegmentCount);
        }
        else
        {
            // headers of every scan: DHT tables up to 4 x 277 bytes, and the blob
            total = g.Header.Length + 4096 + g.Scans.Sum(sc => 1300L + sc.Sos.Length + 3L * sc.SegmentCount);
            if (g.Lossless)
            {
                // A Huffman code made for the 17 categories needs 5 bits on average at most; then come the bits of the difference. Twice that for 0xFF bytes.
                foreach (var sc in g.Scans) total += (long)sc.TotalMcus * sc.Comps.Length * (5 + Math.Min(g.Precision - sc.Al + 1, 15)) / 4 + 8L * sc.SegmentCount;
            }
            else
            {
                // A bound for each block that covers all scans of a script like libjpeg's; a longer script can take some more in each. The MCU grid (dummy blocks
                // included) is what the coder walks, plus one MCU of slack for its capacity guard.
                int block = g.Precision == 12 ? g.Arithmetic ? DeepArithmeticBytesPerBlock : DeepBytesPerBlock : g.Arithmetic ? ArithmeticBytesPerBlock : OptimizedBytesPerBlock;
                if (g.Scans.Count > 10) block += 28 * g.Scans.Count;
                total += (g.GridBlocks + Math.Max(10, g.BlocksPerGridMcu)) * block;
            }
        }
        if (total > int.MaxValue) throw new ArgumentOutOfRangeException("width", "Image is too large.");
        return (int)total;
    }

    // ------------------------------------------------------------------
    // Header blob (tiny metadata, built on the host)
    // ------------------------------------------------------------------

    private static void Segment(List<byte> o, int marker, ReadOnlySpan<byte> payload)
    {
        int len = payload.Length + 2;
        if (len > 65535) throw new ArgumentException($"A segment holds 65533 bytes at most, this one (marker 0x{marker:X2}) would have {payload.Length}.", "options");
        o.Add(0xFF);
        o.Add((byte)marker);
        o.Add((byte)(len >> 8));
        o.Add((byte)len);
        o.AddRange(payload);
    }

    private static byte[] BuildHeader(Plan g, JpegEncodeOptions options)
    {
        var o = new List<byte>(1024) { 0xFF, 0xD8 };
        if (options.JfifHeader ?? (g.Colors is JpegFileColors.Gray or JpegFileColors.YCbCr))
        {
            var (x, y) = options.Density;
            Segment(o, 0xE0, [.. "JFIF\0"u8, 1, 1, (byte)options.DensityUnit, (byte)(x >> 8), (byte)x, (byte)(y >> 8), (byte)y, 0, 0]);
        }
        if (options.AdobeMarker ?? (g.Colors is JpegFileColors.Rgb or JpegFileColors.Cmyk or JpegFileColors.Ycck))
            Segment(o, 0xEE, [.. "Adobe"u8, 0, 100, 0, 0, 0, 0, (byte)(g.Colors switch { JpegFileColors.YCbCr => 1, JpegFileColors.Ycck => 2, _ => 0 })]);
        AddMetadata(o, options);

        // the quantization tables in the order the components ask for them
        if (!g.Lossless)
        {
            foreach (int t in g.Quant.Take(g.NumComps).Distinct())
            {
                var table = g.QuantTables[t];
                bool wide = table.Any(v => v > 255);
                var p = new List<byte> { (byte)((wide ? 0x10 : 0) | t) };
                foreach (int v in table)
                {
                    if (wide) p.Add((byte)(v >> 8));
                    p.Add((byte)v);
                }
                Segment(o, 0xDB, p.ToArray());
            }
        }
        bool baseline = g.Precision == 8 && !g.Quant.Take(g.NumComps).Any(t => g.QuantTables[t].Any(v => v > 255));
        int sofMarker = g.Arithmetic ? g.Progressive ? 0xCA : 0xC9 : g.Progressive ? 0xC2 : g.Lossless ? 0xC3 : baseline ? 0xC0 : 0xC1;
        var sof = new List<byte> { (byte)g.Precision, (byte)(g.Height >> 8), (byte)g.Height, (byte)(g.Width >> 8), (byte)g.Width, (byte)g.NumComps };
        for (int c = 0; c < g.NumComps; c++) sof.AddRange([(byte)g.Id[c], (byte)(g.H[c] << 4 | g.V[c]), (byte)g.Quant[c]]);
        Segment(o, sofMarker, sof.ToArray());
        if (g.OneScan)
        {
            // everything up to the coded data; the other files get their tables and scan headers on the accelerator
            foreach (int t in g.Table.Take(g.NumComps).Distinct())
            {
                AddHuffman(o, t, t == 0 ? JpegTables.DcLumBits : JpegTables.DcChrBits, t == 0 ? JpegTables.DcLumVals : JpegTables.DcChrVals);
                AddHuffman(o, 0x10 | t, t == 0 ? JpegTables.AcLumBits : JpegTables.AcChrBits, t == 0 ? JpegTables.AcLumVals : JpegTables.AcChrVals);
            }
            o.AddRange(g.Scans[0].Sos);
        }
        return o.ToArray();
    }

    /// <summary>EXIF, XMP, ICC profile, comments and the caller's own segments.</summary>
    private static void AddMetadata(List<byte> o, JpegEncodeOptions options)
    {
        if (options.ExifOrientation != 1)
        {
            if (options.Exif != null) throw new ArgumentException("ExifOrientation writes EXIF data of its own: put the orientation into Exif.", nameof(options));
            // "Exif\0\0", big-endian TIFF header, IFD0 with one SHORT entry: Orientation.
            Segment(o, 0xE1, [.. "Exif\0\0MM\0"u8, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, (byte)options.ExifOrientation, 0, 0, 0, 0, 0, 0]);
        }
        if (options.Exif is { } exif)
        {
            Need(exif.Length is >= 8 and <= 65527 && ((exif[0], exif[1]) is (0x49, 0x49) or (0x4D, 0x4D)), "Exif starts with its TIFF header (\"II\" or \"MM\") and has at most 65527 bytes.");
            Segment(o, 0xE1, [.. "Exif\0\0"u8, .. exif]);
        }
        if (options.Xmp is { } xmp)
        {
            Need(xmp.Length <= 65504, "An XMP packet has at most 65504 bytes.");
            Segment(o, 0xE1, [.. "http://ns.adobe.com/xap/1.0/\0"u8, .. xmp]);
        }
        if (options.ExtendedXmp is { Length: > 0 } extended)
        {
            // each part: the digest by which the main packet names this one, the size of the whole, the part's place in it
            byte[] digest = Encoding.ASCII.GetBytes(JpegMetadata.ExtendedXmpDigest(options.Xmp)
                ?? throw new ArgumentException("Xmp has to name the extended packet: xmpNote:HasExtendedXMP with its MD5 digest.", nameof(options)));
            static byte[] Be32(int v) => [(byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v];
            const int most = 65400;
            for (int at = 0; at < extended.Length; at += most)
                Segment(o, 0xE1, [.. Encoding.ASCII.GetBytes(JpegMetadata.ExtendedXmpKey), .. digest, .. Be32(extended.Length), .. Be32(at), .. extended.AsSpan(at, Math.Min(most, extended.Length - at))]);
        }
        if (options.IccProfile is { Length: > 0 } icc)
        {
            const int most = 65533 - 14;
            Need(icc.Length <= 255 * most, $"An ICC profile has at most {255 * most} bytes.");
            int parts = CeilDiv(icc.Length, most);
            for (int i = 0; i < parts; i++)
                Segment(o, 0xE2, [.. "ICC_PROFILE\0"u8, (byte)(i + 1), (byte)parts, .. icc.AsSpan(i * most, Math.Min(most, icc.Length - i * most))]);
        }
        if (options.Photoshop is { Length: > 0 } resources)
        {
            const int most = 65533 - 14;
            for (int at = 0; at < resources.Length; at += most) Segment(o, 0xED, [.. "Photoshop 3.0\0"u8, .. resources.AsSpan(at, Math.Min(most, resources.Length - at))]);
        }
        foreach (string comment in options.Comments ?? []) Segment(o, 0xFE, Encoding.UTF8.GetBytes(comment));
        foreach (var (marker, data) in options.ExtraSegments ?? [])
        {
            Need(marker is (>= 0xE0 and <= 0xEF) or 0xFE, "ExtraSegments: markers 0xE0 to 0xEF (APP0 to APP15) and 0xFE (comment).");
            Segment(o, marker, data);
        }
    }

    private static void AddHuffman(List<byte> o, int classAndId, int[] bits, int[] vals)
        => Segment(o, 0xC4, [(byte)classAndId, .. bits.Take(16).Select(b => (byte)b), .. vals.Select(v => (byte)v)]);

    // ------------------------------------------------------------------
    // Constants and metadata for the kernels
    // ------------------------------------------------------------------

    /// <summary>Huffman encode table from <paramref name="at"/> on: value = code | length &lt;&lt; 16 per symbol (jpeg_make_c_derived_tbl).</summary>
    private static void FillHuffmanCodes(int[] target, int at, int[] bits, int[] vals)
    {
        int code = 0, k = 0;
        for (int len = 1; len <= 16; len++)
        {
            for (int i = 0; i < bits[len - 1]; i++)
            {
                target[at + vals[k]] = code | (len << 16);
                code++;
                k++;
            }
            code <<= 1;
        }
    }

    private static readonly (int[] Bits, int[] Vals)[] AnnexK =
    [
        (JpegTables.DcLumBits, JpegTables.DcLumVals), (JpegTables.DcChrBits, JpegTables.DcChrVals),
        (JpegTables.AcLumBits, JpegTables.AcLumVals), (JpegTables.AcChrBits, JpegTables.AcChrVals),
    ];

    /// <summary>The Annex K tables as JpegScanEncoderKernels.GenTables leaves its own.</summary>
    private static int[] BuildAnnexKTables()
    {
        var t = new int[4 * JpegEncMeta.TabStride];
        for (int slot = 0; slot < 4; slot++)
        {
            var (bits, vals) = AnnexK[slot];
            int at = slot * JpegEncMeta.TabStride;
            FillHuffmanCodes(t, at + JpegEncMeta.TabCodes, bits, vals);
            for (int i = 0; i < 16; i++) t[at + JpegEncMeta.TabBits + 1 + i] = bits[i];
            t[at + JpegEncMeta.TabCount] = vals.Length;
            vals.CopyTo(t, at + JpegEncMeta.TabVals);
        }
        return t;
    }

    private static int[] BuildConstants(Plan g, JpegEncodeOptions options)
    {
        var c = new int[JpegEncMeta.KSize];
        for (int k = 0; k < 64; k++)
        {
            int n = JpegTables.ZigZag[k];
            c[JpegEncMeta.KUnZigzag + n] = k;
            for (int t = 0; t < g.QuantTables.Length; t++)
            {
                c[JpegEncMeta.KQuantAll + 64 * t + n] = g.QuantTables[t][k] * 8;
                if (t < 2) c[JpegEncMeta.KQuant0 + 64 * t + n] = g.QuantTables[t][k] * 8;
            }
        }
        for (int t = 0; t < 4; t++) FillHuffmanCodes(c, JpegEncMeta.KHuff + 256 * t, AnnexK[t].Bits, AnnexK[t].Vals);
        JpegArithmeticKernels.States.CopyTo(c, JpegEncMeta.KArith);
        for (int t = 0; t < 2; t++)
        {
            var a = t == 0 ? options.LuminanceConditioning : options.ChrominanceConditioning;
            c[JpegEncMeta.KConditioning + t] = a.DcLower | a.DcUpper << 4 | a.AcSplit << 8;
        }
        return c;
    }

    private static int[] BuildMeta(Plan g, JpegEncodeOptions options, long outputLength)
    {
        var m = new int[JpegEncMeta.Size];
        var one = g.Scans[0];
        m[JpegEncMeta.OutPos] = g.Header.Length;
        m[JpegEncMeta.OutBound] = (int)Math.Min(outputLength, int.MaxValue);
        m[JpegEncMeta.ScanDataStart] = g.Header.Length;
        for (int s = 0; s < g.Scans.Count; s++)
        {
            var sc = g.Scans[s];
            int b = JpegEncMeta.Scans + s * JpegEncMeta.ScanStride;
            m[b + JpegEncMeta.SKind] = sc.Kind;
            m[b + JpegEncMeta.SNs] = sc.Comps.Length;
            sc.Comps.CopyTo(m, b + JpegEncMeta.SComp);
            m[b + JpegEncMeta.SSs] = sc.Ss;
            m[b + JpegEncMeta.SSe] = sc.Se;
            m[b + JpegEncMeta.SAh] = sc.Ah;
            m[b + JpegEncMeta.SAl] = sc.Al;
            m[b + JpegEncMeta.STotalMcus] = sc.TotalMcus;
            m[b + JpegEncMeta.SSegCount] = sc.SegmentCount;
            m[b + JpegEncMeta.SSlot] = sc.Slot;
            m[b + JpegEncMeta.SMcusX] = sc.McusX;
            m[b + JpegEncMeta.SSosOff] = sc.SosOffset;
            m[b + JpegEncMeta.SSosLen] = sc.Sos.Length;
            m[b + JpegEncMeta.SDhtCount] = sc.Dht.Length;
            sc.Dht.CopyTo(m, b + JpegEncMeta.SDht);
            m[b + JpegEncMeta.SBlocksPerMcu] = sc.BlocksPerMcu;
            m[b + JpegEncMeta.SBand] = sc.Se - sc.Ss + 1;
            m[b + JpegEncMeta.SRestart] = sc.Restart;
            m[b + JpegEncMeta.SBlockBytes] = sc.BlockBytes;
        }
        m[JpegEncMeta.Width] = g.Width;
        m[JpegEncMeta.Height] = g.Height;
        m[JpegEncMeta.NumComps] = g.NumComps;
        m[JpegEncMeta.MaxH] = g.MaxH;
        m[JpegEncMeta.MaxV] = g.MaxV;
        m[JpegEncMeta.RestartInterval] = one.Restart;
        m[JpegEncMeta.McusX] = one.McusX;
        m[JpegEncMeta.McusY] = one.TotalMcus / one.McusX;
        m[JpegEncMeta.TotalMcus] = one.TotalMcus;
        m[JpegEncMeta.SegCount] = one.SegmentCount;
        m[JpegEncMeta.SlotSize] = one.Slot;
        m[JpegEncMeta.HeaderLen] = g.Header.Length;
        m[JpegEncMeta.DstBase] = one.SegmentCount == 1 ? g.Header.Length : 0;
        m[JpegEncMeta.BlocksPerMcu] = one.BlocksPerMcu;
        m[JpegEncMeta.MaxSample] = (1 << g.Precision) - 1;
        m[JpegEncMeta.InputBytes] = BytesPerPixel(options) / 4;
        m[JpegEncMeta.InputMax] = options.NativeSamples ? m[JpegEncMeta.MaxSample] : options.InputFormat == PixelFormat.Rgba16 ? 65535 : 255;
        m[JpegEncMeta.Smoothing] = g.Smoothing;
        m[JpegEncMeta.InvertRgb] = options.InputColors == JpegInputColors.Cmyk ? 1 : 0;
        for (int c = 0; c < g.NumComps; c++)
        {
            m[JpegEncMeta.Conversion + c] = g.Conversion[c];
            int b = JpegEncMeta.Comp + c * JpegEncMeta.CompStride;
            m[b + JpegEncMeta.CH] = g.H[c];
            m[b + JpegEncMeta.CV] = g.V[c];
            m[b + JpegEncMeta.CWidthInBlocks] = g.Wib[c];
            m[b + JpegEncMeta.CHeightInBlocks] = g.Hib[c];
            m[b + JpegEncMeta.CCoefOffset] = (int)g.CoefOffset[c];
            m[b + JpegEncMeta.CPlaneOffset] = (int)g.PlaneOffset[c];
            m[b + JpegEncMeta.CPlaneStride] = g.Wib[c] * (g.Lossless ? 1 : 8);
            m[b + JpegEncMeta.CBlockPrefix] = g.BlockPrefix[c];
            m[b + JpegEncMeta.CQuant] = g.Quant[c];
            m[b + JpegEncMeta.CDcTbl] = g.Table[c];
            m[b + JpegEncMeta.CAcTbl] = g.Table[c];
            m[b + JpegEncMeta.CHf] = g.MaxH / g.H[c];
            m[b + JpegEncMeta.CVf] = g.MaxV / g.V[c];
            m[b + JpegEncMeta.CDsRows] = g.DsRows[c];
        }
        return m;
    }
}
