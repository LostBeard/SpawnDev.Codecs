// The FLAC encoder's settings beyond the levels (FlacEncodeOptions): 4 to 32 bits per sample, orders up to 32, windows, precision, partition orders, a least
// bit rate, the streamable subset, and every metadata block (seek table, pictures, cue sheet, applications).
//
// Every file has to decode to its source; what a setting asks for is read from the frames' own bits. With CODECS_DUMP_DIR set (desktop runs) each file is written there with its source,
// for scripts/audio/check_flac_encoder.py check <folder>, which has libFLAC decode it, check its blocks and seek in it.
// TestData/FlacEnc/blocks_libflac.bin: what stands before the sound in a file libFLAC 1.5.0 wrote with one of each block (check_flac_encoder.py blocks).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Flac;
using SpawnDev.Codecs.Container.Ogg;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;
using K = SpawnDev.Codecs.Audio.Flac.FlacEncodeKernels;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>What a mono frame's subframe header says. Type: 0 constant, 1 verbatim, 2 fixed, 3 linear prediction.</summary>
    private readonly record struct FlacSubframe(int Samples, int Bytes, int Type, int Order, int Wasted, int Precision, int PartitionOrder);

    /// <summary>The subframes of a mono file.</summary>
    private static List<FlacSubframe> FlacMonoSubframes(byte[] file)
    {
        var m = FlacMetadata.Read(file);
        True(m.Channels == 1, "a mono file");
        var starts = FlacFrameOffsets(file);
        var list = new List<FlacSubframe>();
        for (int f = 0; f < starts.Count; f++)
        {
            int end = f + 1 < starts.Count ? starts[f + 1] : file.Length;
            var r = new FlacBitReader(file.AsSpan(starts[f], end - starts[f]));
            r.ReadBits(16);
            int blockCode = (int)r.ReadBits(4), rateCode = (int)r.ReadBits(4);
            r.ReadBits(8);
            r.ReadUtf8VariableLength(7);
            if (blockCode == 6) r.ReadBits(8);
            if (blockCode == 7) r.ReadBits(16);
            if (rateCode == 12) r.ReadBits(8);
            if (rateCode is 13 or 14) r.ReadBits(16);
            r.ReadBits(8);
            int samples = (int)Math.Min(m.MaxBlockSize, m.TotalSamplesPerChannel - (long)f * m.MaxBlockSize);
            int code = (int)r.ReadBits(7), wasted = 0;
            if (r.ReadBits(1) == 1) wasted = r.ReadUnary() + 1;
            int type = code >= 32 ? 3 : code >= 8 ? 2 : code, order = code >= 32 ? code - 31 : code >= 8 ? code - 8 : 0, precision = 0, partitions = 0;
            if (type >= 2)
            {
                for (int bit = 0; bit < order * (m.BitsPerSample - wasted); bit++) r.ReadBits(1);
                if (type == 3)
                {
                    precision = (int)r.ReadBits(4) + 1;
                    r.ReadBits(5);
                    for (int c = 0; c < order; c++) r.ReadBits(precision);
                }
                r.ReadBits(2);
                partitions = (int)r.ReadBits(4);
            }
            list.Add(new FlacSubframe(samples, end - starts[f], type, order, wasted, precision, partitions));
        }
        return list;
    }

    /// <summary>Encodes, decodes again and compares; the file, or null after noting what is wrong.</summary>
    private static async Task<byte[]?> FlacRoundTrip(FlacEncoderGpu enc, FlacDecoderGpu dec, List<string> failures, string name, int[] pcm, int channels, int rate, int bits, FlacEncodeOptions o)
    {
        try
        {
            byte[] file = await enc.EncodeAsync(pcm, channels, rate, bits, o);
            if (!OperatingSystem.IsBrowser() && Environment.GetEnvironmentVariable("CODECS_DUMP_DIR") is { Length: > 0 } folder)
            {
                Directory.CreateDirectory(folder);
                string path = Path.Combine(folder, string.Concat(name.Select(c => char.IsLetterOrDigit(c) ? c : '_')));
                System.IO.File.WriteAllBytes(path + ".flac", file);
                System.IO.File.WriteAllBytes(path + ".s32", System.Runtime.InteropServices.MemoryMarshal.AsBytes(pcm.AsSpan()).ToArray());
            }
            var r = await dec.DecodeAsync(file);
            if (r.Channels != channels || r.SampleRateHz != rate || r.BitsPerSample != bits) failures.Add($"{name}: the decoder sees {r.Channels} channels, {r.SampleRateHz} Hz, {r.BitsPerSample} bits");
            else if (r.BadFrames != 0 || r.LostSamples != 0 || (pcm.Length > 0 && !r.Md5Matches)) failures.Add($"{name}: {r.BadFrames} bad frames, {r.LostSamples} samples lost, MD5 right: {r.Md5Matches}");
            else if (FirstDifference(r.InterleavedSamples, pcm) is int d && d >= 0) failures.Add($"{name}: sample {d} differs");
            else return file;
        }
        catch (Exception ex) { failures.Add($"{name}: {ex.GetType().Name}: {ex.Message}"); }
        return null;
    }

    /// <summary>Blocks of 1024 stereo samples: tones, tones with low bits unused, noise at full scale, opposite extremes at random and as constants, silence, extremes in one channel; then 77 more.</summary>
    private static int[] FlacEveryKindOfBlock(int bits)
    {
        const int block = 1024;
        long hi = (1L << (bits - 1)) - 1, lo = -hi - 1;
        var random = new Random(bits);
        var pcm = new int[2 * (7 * block + 77)];
        for (int i = 0; i < pcm.Length / 2; i++)
        {
            double tone = hi * 0.7 * Math.Sin(i * 0.05), other = hi * 0.6 * Math.Sin(i * 0.05 + 0.2) + hi * 0.1 * Math.Sin(i * 0.4);
            int unused = bits / 2;
            (long l, long r) = (i / block) switch
            {
                0 or 7 => ((long)tone, (long)other),
                1 => ((long)tone >> unused << unused, (long)other >> unused << unused),
                2 => (random.NextInt64(lo, hi + 1), random.NextInt64(lo, hi + 1)),
                3 => random.Next(2) == 0 ? (hi, lo) : (lo, hi),
                4 => (lo, hi),
                5 => (0, 0),
                _ => (i % 3 == 0 ? hi : lo, 0),
            };
            pcm[2 * i] = (int)l;
            pcm[2 * i + 1] = (int)r;
        }
        return pcm;
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_EveryBitDepth_AtFullScale_Lossless()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var dec = new FlacDecoderGpu(acc);
            var failures = new List<string>();
            for (int bits = 4; bits <= 32; bits++)
            {
                var pcm = FlacEveryKindOfBlock(bits);
                var o = new FlacEncodeOptions { BlockSize = 1024, CompressionLevel = 5 + bits % 4, Padding = 0 };
                await FlacRoundTrip(enc, dec, failures, $"{bits} bits", pcm, 2, 48000, bits, o);
                if (bits is not (31 or 32)) continue;
                // the side signal, which has a bit more than the samples, wherever it can stand
                foreach (var mode in Enum.GetValues<FlacChannelMode>())
                    await FlacRoundTrip(enc, dec, failures, $"{bits} bits {mode}", pcm, 2, 48000, bits, o with { ChannelMode = mode, CompressionLevel = 2 });
                await FlacRoundTrip(enc, dec, failures, $"{bits} bits as four channels", pcm[..(pcm.Length / 4 * 4)], 4, 192000, bits, o);
            }
            // floats: the nearest integer, halves away from zero, cut at full scale
            var random = new Random(5);
            float[] special = [0, 1, -1, 1.5f, -1.5f, 0.99999994f, -0.99999994f, 0.5f, 3e-10f, -3e-10f, 2.3283064e-10f, -2.3283064e-10f, float.Epsilon];
            var floats = special.Concat(Enumerable.Range(0, 3000).Select(i => (float)((random.NextDouble() * 2 - 1) * Math.Pow(2, -(i % 32))))).ToArray();
            foreach (int bits in new[] { 8, 16, 24, 25, 26, 31, 32 })
            {
                double full = Math.Pow(2, bits - 1);
                var want = floats.Select(x => (int)Math.Clamp(Math.Round(x * full, MidpointRounding.AwayFromZero), -full, full - 1)).ToArray();
                var r = await dec.DecodeAsync(await enc.EncodeAsync(floats, 1, 48000, bits));
                int d = FirstDifference(r.InterleavedSamples, want);
                if (d >= 0) failures.Add($"floats to {bits} bits: {floats[d]} becomes {r.InterleavedSamples[d]}, not {want[d]}");
            }
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new int[2], 1, 48000, 33), "33 bits");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(new int[2], 1, 48000, 3), "3 bits");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A sound that high orders of linear prediction help with: 14 tones over a little noise, mono, 16 bits.</summary>
    private static int[] FlacManyTones(int samples, int seed)
    {
        var random = new Random(seed);
        var tones = Enumerable.Range(0, 14).Select(t => (Step: 0.02 + t * t * 0.013 + random.NextDouble() * 0.01, Phase: random.NextDouble() * 6, Level: 1500.0 / (1 + t * 0.2))).ToArray();
        return Enumerable.Range(0, samples).Select(i => (int)Math.Round(tones.Sum(t => t.Level * Math.Sin(i * t.Step + t.Phase)) * (0.6 + 0.4 * Math.Sin(i * 0.0007)) + random.Next(-3, 4))).ToArray();
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_OrderPrecisionAndPartitions_AreAsAskedFor()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var dec = new FlacDecoderGpu(acc);
            var failures = new List<string>();
            var pcm = FlacManyTones(3 * 4096 + 1000, 1);
            async Task<(int Bytes, List<FlacSubframe> Subframes)> Run(string name, FlacEncodeOptions o, int[]? sound = null)
            {
                var file = await FlacRoundTrip(enc, dec, failures, name, sound ?? pcm, 1, 44100, 16, o with { Padding = 0 });
                return file == null ? (0, []) : (file.Length, FlacMonoSubframes(file));
            }
            var level = new FlacEncodeOptions { CompressionLevel = 8 };

            // orders: none above the highest, and the higher ones are of use
            var sizes = new Dictionary<int, int>();
            foreach (int order in new[] { 0, 1, 2, 3, 7, 8, 12, 13, 16, 24, 31, 32 })
            {
                var (bytes, subframes) = await Run($"order {order}", level with { MaxLpcOrder = order });
                sizes[order] = bytes;
                int most = subframes.Where(s => s.Type == 3).Select(s => s.Order).DefaultIfEmpty(0).Max();
                if (most > order) failures.Add($"order {order}: a subframe has order {most}");
                if (order == 32 && most <= 16) failures.Add($"order 32: the highest one used is {most}");
            }
            if (sizes[8] >= sizes[2] * 0.96 || sizes[16] >= sizes[8] * 0.96 || sizes[32] >= sizes[12] * 0.8) failures.Add("higher orders do not help: " + string.Join(", ", sizes));
            // a level without linear prediction, given an order
            var (_, first) = await Run("level 0 with order 9", new FlacEncodeOptions { CompressionLevel = 0, MaxLpcOrder = 9 });
            if (!first.Any(s => s.Type == 3)) failures.Add("level 0 with order 9: no linear prediction");

            // the coefficients' bits, given or the best
            int free = 0, least = int.MaxValue;
            for (int precision = 4; precision <= 15; precision++)
            {
                var (bytes, subframes) = await Run(precision == 4 ? "any precision" : $"precision {precision}", level with { CoefficientPrecision = precision == 4 ? null : precision });
                if (precision == 4) free = bytes;
                else least = Math.Min(least, bytes);
                foreach (var s in subframes)
                    if (s.Type == 3 && (precision == 4 ? s.Precision is < 5 or > 15 : s.Precision != precision)) failures.Add($"precision {precision}: a subframe has {s.Precision}");
            }
            if (free > least * 1.002) failures.Add($"the precision by estimate: {free} bytes, the best fixed one {least}");

            // partition orders: the one asked for, or the highest that the block and the predictor allow
            var large = FlacManyTones(32768 + 4096, 2);
            for (int p = 0; p <= 15; p++)
            {
                var (_, subframes) = await Run($"partition order {p}", new FlacEncodeOptions { BlockSize = 32768, MinPartitionOrder = p, MaxPartitionOrder = p }, large);
                foreach (var s in subframes)
                {
                    int want = Math.Min(p, System.Numerics.BitOperations.TrailingZeroCount(s.Samples));
                    while ((s.Samples >> want) <= s.Order) want--;
                    if (s.Type >= 2 && s.PartitionOrder != want) failures.Add($"partition order {p}: a block of {s.Samples} with order {s.Order} has {s.PartitionOrder}, not {want}");
                }
            }
            var (_, between) = await Run("partition orders 3 to 5", level with { MinPartitionOrder = 3, MaxPartitionOrder = 5, BlockSize = 4096 });
            if (between.Any(s => s.Type >= 2 && s.Samples == 4096 && s.PartitionOrder is < 3 or > 5)) failures.Add("partition orders 3 to 5: another one");

            // the longest and shortest blocks with every setting high
            var most32 = new FlacEncodeOptions { CompressionLevel = 8, MaxLpcOrder = 32, MaxPartitionOrder = 15, OrdersPerWindow = 3 };
            await Run("blocks of 65535", most32 with { BlockSize = 65535 }, FlacManyTones(65535 + 40, 3));
            await Run("blocks of 16", most32 with { BlockSize = 16 }, FlacManyTones(16 * 30 + 5, 4));
            await Run("blocks of 17", most32 with { BlockSize = 17 }, FlacManyTones(17 * 30 + 1, 5));

            // more to choose from, smaller files
            var levels = new List<int>();
            for (int l = 0; l <= 8; l++) levels.Add((await Run($"level {l}", new FlacEncodeOptions { CompressionLevel = l })).Bytes);
            int all = (await Run("every order", level with { OrdersPerWindow = 32 })).Bytes;
            Console.WriteLine($"[report] levels 0 to 8: {string.Join(", ", levels)}; every order of every window {all}; highest order " + string.Join(", ", sizes.Select(s => $"{s.Key}: {s.Value}")));
            if (all > levels[8] * 1.001 || levels[8] > levels[5] || levels[5] > levels[3] || levels[3] > levels[2]) failures.Add("the levels' sizes are not in order");

            foreach (var bad in new FlacEncodeOptions[]
            {
                new() { MaxLpcOrder = 33 }, new() { MaxLpcOrder = -1 }, new() { CoefficientPrecision = 4 }, new() { CoefficientPrecision = 16 }, new() { OrdersPerWindow = 0 }, new() { MinPartitionOrder = 16 },
                new() { MaxPartitionOrder = -1 }, new() { MinPartitionOrder = 5, MaxPartitionOrder = 4 }, new() { SeekPlaceholders = -1 }, new() { SeekPointInterval = 0 }, new() { BlockSize = 15 },
            })
                await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(pcm, 1, 44100, 16, bad), bad.ToString());
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private const string FlacAllWindows = "bartlett;bartlett_hann;blackman;blackman_harris_4term_92db;connes;flattop;gauss(0.2);hamming;hann;kaiser_bessel;nuttall;rectangle;triangle;" +
        "tukey(0.5);partial_tukey(2);punchout_tukey(3/0.2/0.3);subdivide_tukey(4);welch";

    /// <summary>A window's value at sample i of n by the formulas in libFLAC's window.c; for the pieces with tapers by their description.</summary>
    private static double FlacWindowValue(FlacWindow w, (double From, double To)[]? pieces, double taper, int i, int n)
    {
        double t = n > 1 ? (double)i / (n - 1) : 0.5, k = 2 * t - 1;
        double Cosines(params double[] a) => a.Select((x, m) => (m % 2 == 0 ? x : -x) * Math.Cos(2 * Math.PI * m * t)).Sum();
        if (pieces != null)
        {
            foreach (var (from, to) in pieces)
            {
                int start = (int)(from * n), end = (int)(to * n), ramp = (int)(taper / 2 * (end - start)), edge = Math.Min(i - start, end - 1 - i);
                if (edge >= 0) return edge < ramp ? 0.5 - 0.5 * Math.Cos(Math.PI * (edge + 0.5) / ramp) : 1;
            }
            return 0;
        }
        return w.Kind switch
        {
            FlacWindowKind.Bartlett => t <= 0.5 ? 2 * t : 2 - 2 * t,
            FlacWindowKind.BartlettHann => 0.62 - 0.48 * Math.Abs(t - 0.5) - 0.38 * Math.Cos(2 * Math.PI * t),
            FlacWindowKind.Blackman => Cosines(0.42, 0.5, 0.08),
            FlacWindowKind.BlackmanHarris4Term92Db => Cosines(0.35875, 0.48829, 0.14128, 0.01168),
            FlacWindowKind.Connes => (1 - k * k) * (1 - k * k),
            FlacWindowKind.Flattop => Cosines(0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
            FlacWindowKind.Gauss => Math.Exp(-0.5 * (k / w.Parameter) * (k / w.Parameter)),
            FlacWindowKind.Hamming => Cosines(0.54, 0.46),
            FlacWindowKind.Hann => Cosines(0.5, 0.5),
            FlacWindowKind.KaiserBessel => Cosines(0.402, 0.498, 0.098, 0.001),
            FlacWindowKind.Nuttall => Cosines(0.3635819, 0.4891775, 0.1365995, 0.0106411),
            FlacWindowKind.Rectangle => 1,
            FlacWindowKind.Triangle => 2.0 * Math.Min(i + 1, n - i) / (n + 1),
            FlacWindowKind.Welch => 1 - k * k,
            _ => double.NaN,
        };
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_Windows_HaveTheirShapes_AndGivePredictors()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var dec = new FlacDecoderGpu(acc);
            var failures = new List<string>();
            var windows = FlacWindow.Parse(FlacAllWindows);
            Equal(Enum.GetValues<FlacWindowKind>().Length, windows.Select(w => w.Kind).Distinct().Count(), "kinds of windows");

            // the values, for a full block and a short last one
            var rows = FlacWindow.Rows(windows);
            Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> pieces;
            Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<double>> formulas;
            using (F64EmulationScope.Use(F64EmulationMode.Ieee))
            {
                pieces = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(K.WindowKernel);
                formulas = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<double>>(K.ShapeKernel);
            }
            foreach (var (block, last) in new[] { (4096, 1), (1023, 2), (16, 3), (4608, 500) })
            {
                var (ints, shapes, _) = FlacWindow.Tables(rows, block, last);
                var p = new int[K.PrmInts];
                p[K.PBlock] = block;
                p[K.PLastN] = last;
                using var prm = acc.Allocate1D(p);
                using var table = acc.Allocate1D(ints);
                using var shape = acc.Allocate1D(shapes);
                using var win = acc.Allocate1D<int>(rows.Count * (block + last));
                win.MemSetToZero();
                pieces((int)win.Length, win.View, prm.View, table.View);
                formulas((int)win.Length, win.View, prm.View, table.View, shape.View);
                await acc.SynchronizeAsync();
                int[] got = await win.CopyToHostAsync();
                // the formulas' rows belong to the windows without parts, in order
                var plain = new Queue<FlacWindow>(windows.Where(w => FlacWindow.Rows([w])[0].Kind == K.KShape));
                for (int r = 0; r < rows.Count; r++)
                {
                    if (rows[r].Kind == K.KDifference) continue;
                    var w = rows[r].Kind == K.KShape ? plain.Dequeue() : windows[0];
                    for (int i = 0; i < block + last; i++)
                    {
                        int n = i < block ? block : last;
                        double want = FlacWindowValue(w, rows[r].Pieces, rows[r].Taper, i < block ? i : i - block, n) * 65536;
                        if (Math.Abs(got[r * (block + last) + i] - want) <= 0.51) continue;
                        failures.Add($"row {r} ({(rows[r].Kind == K.KShape ? w.Kind.ToString() : "tapers")}), sample {i} of {block} and {last}: {got[r * (block + last) + i]}, not {want:f2}");
                        break;
                    }
                }
                Equal(0, plain.Count, "formulas left over");
            }

            // each of them in an encode; and all together, which cannot be much larger than the best of them
            var pcm = FlacManyTones(4 * 4096 + 700, 6);
            var o = new FlacEncodeOptions { CompressionLevel = 7, Padding = 0 };
            int best = int.MaxValue;
            var report = new List<string>();
            foreach (var w in windows)
            {
                var file = await FlacRoundTrip(enc, dec, failures, $"window {w.Kind}", pcm, 1, 44100, 16, o with { Windows = [w] });
                if (file == null) continue;
                report.Add($"{w.Kind} {file.Length}");
                best = Math.Min(best, file.Length);
                if (!FlacMonoSubframes(file).Any(s => s.Type == 3)) failures.Add($"window {w.Kind}: no linear prediction");
            }
            var together = await FlacRoundTrip(enc, dec, failures, "every window", pcm, 1, 44100, 16, o with { Windows = windows });
            Console.WriteLine($"[report] {string.Join(", ", report)}; together {together?.Length}");
            if (together != null && together.Length > best * 1.001) failures.Add($"every window together: {together.Length} bytes, the best alone {best}");
            // enough windows and samples for several passes over the working memory
            await FlacRoundTrip(enc, dec, failures, "subdivided into 13", FlacEncSynth(20 * 4096 + 9, 2, 16, 8), 2, 44100, 16, o with { Windows = [FlacWindow.SubdivideTukey(13)], OrdersPerWindow = 1 });
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(pcm, 1, 44100, 16, o with { Windows = [] }), "no window");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(pcm, 1, 44100, 16, o with { Windows = [FlacWindow.SubdivideTukey(13), FlacWindow.PartialTukey(100)] }), "too many windows");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(30)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_LeastBitRate_Subset_AndVerify()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var dec = new FlacDecoderGpu(acc);
            var failures = new List<string>();
            // silence, constants, a click in silence and a sound, in blocks of 1152 and a last one of 1 sample
            const int block = 1152;
            foreach (int channels in new[] { 1, 2, 3 })
                foreach (bool limit in new[] { false, true })
                {
                    var pcm = new int[channels * (5 * block + 1)];
                    for (int i = 0; i < pcm.Length; i++)
                    {
                        int at = i / channels;
                        pcm[i] = (at / block) switch { 1 => 12345 * (i % channels + 1) % 30000, 2 => at % block == 700 ? 9000 : 0, 3 => (int)(9000 * Math.Sin(at * 0.05)), _ => 0 };
                    }
                    string name = $"{channels} channels{(limit ? " with a least bit rate" : "")}";
                    var file = await FlacRoundTrip(enc, dec, failures, name, pcm, channels, 48000, 16, new FlacEncodeOptions { BlockSize = block, Padding = 0, LimitMinBitrate = limit });
                    if (file == null) continue;
                    var starts = FlacFrameOffsets(file);
                    var bytes = starts.Select((s, f) => (f + 1 < starts.Count ? starts[f + 1] : file.Length) - s).ToArray();
                    if (limit && bytes.Take(5).Any(b => b < block / 8)) failures.Add($"{name}: frames of {string.Join(", ", bytes)} bytes");
                    if (!limit && (bytes[0] > 30 || bytes[1] > 30)) failures.Add($"{name}: silence takes {bytes[0]} bytes, constants {bytes[1]}");
                }

            var sound = FlacEncSynth(9000, 2, 16, 3);
            for (int level = 0; level <= 8; level++)
                foreach (int rate in new[] { 8000, 44100, 96000, 192000 })
                    await enc.EncodeAsync(sound.AsMemory(0, 200), 2, rate, 16, new FlacEncodeOptions { CompressionLevel = level, StreamableSubset = true, Verify = true });
            async Task Outside(string what, int rate, int bits, FlacEncodeOptions o)
            {
                await enc.EncodeAsync(sound.AsMemory(0, 200).ToArray().Select(v => v >> 8).ToArray(), 2, rate, bits, o);     // a FLAC file, but
                await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(sound, 2, rate, bits, o with { StreamableSubset = true }), what);
            }
            await Outside("blocks above 4608", 48000, 16, new() { BlockSize = 4609 });
            await Outside("blocks above 16384", 96000, 16, new() { BlockSize = 16385 });
            await Outside("order 13", 44100, 16, new() { MaxLpcOrder = 13 });
            await Outside("partition order 9", 44100, 16, new() { MaxPartitionOrder = 9 });
            await Outside("17 bits", 44100, 17, new());
            await Outside("700001 Hz", 700001, 16, new());
            await Outside("channel mask", 44100, 16, new() { ChannelMask = 0x30 });
            await enc.EncodeAsync(sound, 2, 96000, 24, new FlacEncodeOptions { StreamableSubset = true, MaxLpcOrder = 32, BlockSize = 16384, Verify = true });
            await enc.EncodeAsync(Array.Empty<int>(), 2, 96000, 24, new FlacEncodeOptions { Verify = true });
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>The options that put into a file what scripts/audio/flacref/driver.c has libFLAC put into its one.</summary>
    private static FlacEncodeOptions FlacBlocksOptions(string vendor)
    {
        var data = Enumerable.Range(0, 300).Select(i => (byte)(i * 7 + (i >> 8))).ToArray();
        return new FlacEncodeOptions
        {
            CompressionLevel = 5, BlockSize = 4096, Vendor = vendor, Tags = [new("TITLE", "Blocks"), new("ARTIST", "Grüße")], Padding = 100,
            SeekPoints = [12345], SeekPointInterval = 10000, SeekPlaceholders = 3,
            Pictures =
            [
                new FlacPicture { Type = FlacPictureType.FrontCover, MediaType = "image/png", Description = "Vorn €", Width = 640, Height = 480, BitsPerPixel = 8, PaletteColors = 200, Data = data },
                new FlacPicture { Type = FlacPictureType.Illustration, MediaType = FlacPicture.LinkMediaType, Data = "cover.jpg"u8.ToArray() },
            ],
            CueSheet = new FlacCueSheet
            {
                MediaCatalogNumber = "1234567890123", LeadInSamples = 88200, IsCompactDisc = true, LeadOutOffset = 588 * 50,
                Tracks =
                [
                    new FlacCueTrack { Offset = 0, Number = 1, Isrc = "DEA123456789", Indexes = [new(0, 1)] },
                    new FlacCueTrack { Offset = 588 * 20, Number = 2, IsAudio = false, PreEmphasis = true, Indexes = [new(0, 0), new(588 * 3, 1)] },
                ],
            },
            Applications = [new FlacApplication("riff", data[..77])],
        };
    }

    private static int[] FlacBlocksSound() => Enumerable.Range(0, 44100 * 2).Select(i => (i / 2 * 37 % 2000 - 1000) + i % 2 * 5).ToArray();

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task FlacEncoderGpu_MetadataBlocks_AsLibflacWritesThem()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new FlacEncoderGpu(acc);
            using var dec = new FlacDecoderGpu(acc);
            var failures = new List<string>();
            byte[] want = ReadEmbedded(FlacEncPrefix + "blocks_libflac.bin");
            var reference = FlacMetadata.Read(want);
            var pcm = FlacBlocksSound();
            var options = FlacBlocksOptions(reference.Vendor!);
            byte[]? file = await FlacRoundTrip(enc, dec, failures, "blocks", pcm, 2, 44100, 16, options);
            True(file != null, string.Join("\n", failures));
            byte[] head = file!.AsSpan(0, FlacHeaderLength(file)).ToArray();
            Equal(want.Length, head.Length, "bytes before the sound");
            // the frames are not libFLAC's: their sizes in STREAMINFO (12 to 17) and their places in the seek table (8 bytes of 18) differ
            foreach (byte[] h in new[] { want, head })
            {
                h.AsSpan(12, 6).Clear();
                for (int p = 0; p < 6; p++) h.AsSpan(46 + p * 18 + 8, 8).Clear();
            }
            Equal(want.Length, FirstDifference(want, head), "bytes equal to libFLAC's from the start");

            // the seek points lead to their frames
            var m = FlacMetadata.Read(file);
            var frames = FlacFrameOffsets(file);
            Equal("0 8192 12288 16384 28672 36864 - - -", string.Join(" ", m.SeekPoints!.Select(p => p.IsPlaceholder ? "-" : p.SampleNumber.ToString())), "seek points");
            foreach (var p in m.SeekPoints!.Where(p => !p.IsPlaceholder))
                Equal(frames[(int)(p.SampleNumber / 4096)] - m.AudioStart, (int)p.StreamOffset, $"the place of sample {p.SampleNumber}");

            // and everything reads back, also by the decoder
            foreach (var r in new[] { m, reference, (await dec.DecodeAsync(file)).Metadata })
            {
                Equal(2, r.Pictures.Count, "pictures");
                for (int i = 0; i < 2; i++)
                {
                    Equal(PictureText(options.Pictures![i]), PictureText(r.Pictures[i]), $"picture {i}");
                    True(r.Pictures[i].Data.AsSpan().SequenceEqual(options.Pictures![i].Data), $"picture {i}: the data");
                }
                Equal(CueText(options.CueSheet!), CueText(r.CueSheet!), "cue sheet");
                True(r.Applications.Count == 1 && r.Applications[0].Id == "riff" && r.Applications[0].Data.AsSpan().SequenceEqual(options.Applications![0].Data), "application");
                Equal("TITLE=Blocks ARTIST=Grüße", string.Join(" ", r.Tags.Select(t => t.Key + "=" + t.Value)), "tags");
                Equal(100, r.Padding, "padding");
            }

            // points at every frame, points behind the end, more frames than a chunk has, and none at all
            var many = FlacEncSynth(40 * 4096 + 5, 1, 16, 2);
            byte[]? every = await FlacRoundTrip(enc, dec, failures, "a point at every frame", many, 1, 44100, 16, new FlacEncodeOptions { BlockSize = 4096, SeekPointInterval = 1, SeekPoints = [40 * 4096 + 5, long.MaxValue] });
            if (every != null)
            {
                var points = FlacMetadata.Read(every).SeekPoints!;
                var at = FlacFrameOffsets(every);
                Equal(41, points.Count, "points");
                for (int p = 0; p < 41; p++) Equal((p * 4096L, at[p] - at[0], p < 40 ? 4096 : 5), ((long)points[p].SampleNumber, (int)points[p].StreamOffset, (int)points[p].FrameSamples), $"point {p}");
            }
            byte[]? none = await FlacRoundTrip(enc, dec, failures, "empty with placeholders", [], 1, 44100, 16, new FlacEncodeOptions { SeekPointInterval = 100, SeekPlaceholders = 2 });
            if (none != null) True(FlacMetadata.Read(none).SeekPoints is { Count: 2 } p2 && p2.All(p => p.IsPlaceholder), "two placeholders");

            // Ogg: the blocks as packets, comments first; no seek table and padding
            byte[] ogg = await enc.EncodeOggAsync(pcm, 2, 44100, 16, options);
            var packets = OggPacketReader.AssemblePackets(OggPageReader.EnumeratePages(ogg).ToList()).ToList();
            Equal("4 6 6 5 130", string.Join(" ", packets.Skip(1).Take(5).Select(p => p.Data[0].ToString())), "the blocks' types in Ogg");
            Equal(5, packets[0].Data[7] << 8 | packets[0].Data[8], "the number of header packets");
            using (var loader = new SpawnDev.Codecs.Audio.AudioLoaderGpu(acc))
                True((await loader.LoadAsync(ogg)).Audio!.Samples.AsSpan().SequenceEqual(pcm.Select(v => v / 32768f).ToArray()), "the Ogg file's sound");
            if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
            {
                var floats = pcm.Select(v => v / 32768f).ToArray();
                // without the pictures, whose data are none
                True(FfmpegOracle.DecodeFloat(await enc.EncodeAsync(pcm, 2, 44100, 16, options with { Pictures = null }), ".flac").AsSpan().SequenceEqual(floats), "ffmpeg plays the FLAC file");
                True(FfmpegOracle.DecodeFloat(await enc.EncodeOggAsync(pcm, 2, 44100, 16, options with { Pictures = null }), ".oga").AsSpan().SequenceEqual(floats), "ffmpeg plays the Ogg file");
            }

            var cue = options.CueSheet!;
            foreach (var (what, bad) in new (string, FlacEncodeOptions)[]
            {
                ("two file icons", new() { Pictures = Enumerable.Repeat(new FlacPicture { Type = FlacPictureType.FileIcon, MediaType = "image/png", Data = [1] }, 2).ToArray() }),
                ("a picture type", new() { Pictures = [new FlacPicture { Type = (FlacPictureType)21, MediaType = "image/png", Data = [1] }] }),
                ("a media type", new() { Pictures = [new FlacPicture { MediaType = "image/ü", Data = [1] }] }),
                ("a picture above 16 MiB", new() { Pictures = [new FlacPicture { MediaType = "image/png", Data = new byte[1 << 24] }] }),
                ("an application's ID", new() { Applications = [new("abc", [])] }),
                ("a tag's name", new() { Tags = [new("A=B", "c")] }),
                ("a seek point before the start", new() { SeekPoints = [-1] }),
                ("a CD's lead-in", new() { CueSheet = cue with { LeadInSamples = 588 } }),
                ("a lead-in without a CD", new() { CueSheet = cue with { IsCompactDisc = false } }),
                ("a CD's unit", new() { CueSheet = cue with { LeadOutOffset = 589 } }),
                ("a track twice", new() { CueSheet = cue with { Tracks = [cue.Tracks[0], cue.Tracks[0]] } }),
                ("track 0", new() { CueSheet = cue with { Tracks = [cue.Tracks[0] with { Number = 0 }] } }),
                ("a track without index", new() { CueSheet = cue with { Tracks = [cue.Tracks[0] with { Indexes = [] }] } }),
                ("a first index of 2", new() { CueSheet = cue with { Tracks = [cue.Tracks[0] with { Indexes = [new(0, 2)] }] } }),
                ("indexes that jump", new() { CueSheet = cue with { Tracks = [cue.Tracks[0] with { Indexes = [new(0, 0), new(588, 2)] }] } }),
                ("an ISRC", new() { CueSheet = cue with { Tracks = [cue.Tracks[0] with { Isrc = "DE" }] } }),
            })
                await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(new int[8], 1, 44100, 16, bad), what);
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    private static string PictureText(FlacPicture p) => $"{p.Type} {p.MediaType} \"{p.Description}\" {p.Width}x{p.Height} {p.BitsPerPixel} bits {p.PaletteColors} colours";

    private static string CueText(FlacCueSheet s) => $"{s.MediaCatalogNumber} {s.LeadInSamples} {s.IsCompactDisc} out {s.LeadOutOffset}: " +
        string.Join("; ", s.Tracks.Select(t => $"{t.Number} at {t.Offset} {t.Isrc} {t.IsAudio} {t.PreEmphasis} [{string.Join(", ", t.Indexes)}]"));

    [TestMethod(Category = "CpuOnly")]
    public void FlacWindow_Parse_ReadsTheToolsNotation()
    {
        CpuOnlyTest();
        Equal(18, FlacWindow.Parse(FlacAllWindows).Count, "windows");
        True(FlacWindow.Parse("tukey(5e-1)")[0] == FlacWindow.Tukey(), "tukey(5e-1)");
        True(FlacWindow.Parse(" hann ; gauss(0.3);")[1] == FlacWindow.Gauss(0.3), "gauss(0.3)");
        True(FlacWindow.Parse("partial_tukey(3)")[0] == FlacWindow.PartialTukey(3, 0.1, 0.2), "partial_tukey(3)");
        True(FlacWindow.Parse("punchout_tukey(3/0.4)")[0] == FlacWindow.PunchoutTukey(3, 0.4, 0.2), "punchout_tukey(3/0.4)");
        True(FlacWindow.Parse("subdivide_tukey(3/0.8)")[0] == FlacWindow.SubdivideTukey(3, 0.8), "subdivide_tukey(3/0.8)");
        True(FlacWindow.Of(FlacWindowKind.Welch) == FlacWindow.Parse("welch")[0], "welch");
        // one row, two halves, three thirds and what is left without each
        Equal(9, FlacWindow.Rows([FlacWindow.SubdivideTukey(3)]).Count, "rows of subdivide_tukey(3)");
        foreach (string bad in new[] { "", ";", "hanning", "tukey", "tukey()", "tukey(2)", "tukey(0.5", "tukey(0.5/1)", "gauss(0)", "gauss(0.6)", "welch(1)", "partial_tukey(2/1)", "subdivide_tukey(14)", "partial_tukey(1.5)", "partial_tukey(2/0.1/0.2/0.3)", "tukey(NaN)" })
        {
            string? got = null;
            try { got = string.Join(";", FlacWindow.Parse(bad)); }
            catch (FormatException) { }
            True(got == null, $"\"{bad}\" was read as {got}");
        }
    }

    [TestMethod(Category = "CpuOnly")]
    public void FlacMetadata_Read_DamagedBlocks_DoNoHarm()
    {
        CpuOnlyTest();
        byte[] good = ReadEmbedded(FlacEncPrefix + "blocks_libflac.bin");
        var m = FlacMetadata.Read(good);
        Equal((44100L, 44100, 2, 16, good.Length, 9), (m.TotalSamplesPerChannel, m.SampleRateHz, m.Channels, m.BitsPerSample, m.AudioStart, m.SeekPoints!.Count), "samples, rate, channels, bits, start of the sound, seek points");
        // behind an ID3v2 tag of 20 bytes
        byte[] tagged = [.. "ID3"u8, 4, 0, 0, 0, 0, 0, 20, .. new byte[20], .. good];
        Equal(good.Length + 30, FlacMetadata.Read(tagged).AudioStart, "the start of the sound behind an ID3v2 tag");
        var random = new Random(11);
        int read = 0, refused = 0;
        for (int round = 0; round < 20000; round++)
        {
            var bad = (byte[])good.Clone();
            for (int k = random.Next(1, 5); k > 0; k--) bad[random.Next(4, bad.Length)] = random.Next(3) switch { 0 => 0xFF, 1 => 0, _ => (byte)random.Next(256) };
            int length = random.Next(4) == 0 ? random.Next(bad.Length) : bad.Length;
            try { FlacMetadata.Read(bad.AsSpan(0, length)); read++; }
            catch (InvalidDataException) { refused++; }
        }
        True(read > 5000 && refused > 1000, $"{read} read, {refused} refused");
    }
}
