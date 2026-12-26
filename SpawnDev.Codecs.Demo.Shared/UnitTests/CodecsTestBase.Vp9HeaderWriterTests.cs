// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Vp9HeaderWriter: what it writes of a frame, the decoder's Vp9HeaderReader reads back, every field of it; and the options of Vp9EncoderGpu that live in the header:
// the loop filter's sharpness and deltas (Filter), the quantizer deltas (QuantizerDeltas), in the encoder and in files.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Random frames of all four profiles (key, intra-only and inter frames, also of other sizes than their references', with segments, deltas and tiles): the length of
    /// the compressed header, put in on the accelerator, and every other field come back from the decoder's reader.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Vp9HeaderWriter_EveryField_IsReadBackByTheDecoder()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const int frames = 40;
            var place = await acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int>(Vp9HeaderWriter.PlaceLengthKernel);
            using var onDevice = acc.Allocate1D<byte>(Vp9HeaderWriter.MaxBytes);
            using var compressedLength = acc.Allocate1D<long>(1);
            using var headerLength = acc.Allocate1D<long>(1);
            var failures = new List<string>();
            var alignments = new bool[8];
            int longest = 0, keys = 0, intraOnly = 0, explicitSizes = 0;
            for (int profile = 0; profile < 4; profile++)
            {
                var random = new Random(900 + profile);
                int Pick(params int[] values) => values[random.Next(values.Length)];
                bool Flag() => random.Next(2) == 0;
                var reader = new Vp9HeaderReader();
                var held = Vp9HeldDeltas.Default;
                bool sampling = (profile & 1) != 0;
                int space = sampling ? 7 : 2, range = 1, depth = profile < 2 ? 8 : 12, ssX = 1, ssY = 1;
                var slotSizes = new (int Width, int Height)[8];
                var refDeltas = new int[4]; var modeDeltas = new int[2];
                var mask = new int[8]; var data = new int[8, 4]; bool absolute = false;
                for (int n = 0; n < frames; n++)
                {
                    string tag = $"profile {profile} frame {n}";
                    bool key = n % 13 == 0, show = key || random.Next(3) > 0, only = !show && random.Next(3) == 0, resilient = random.Next(4) == 0;
                    if (key)
                    {
                        // a new sequence: its colour format, which its intra-only frames repeat
                        space = sampling && n == 0 ? 7 : random.Next(7);
                        range = space == 7 ? 1 : random.Next(2);
                        (ssX, ssY) = !sampling ? (1, 1) : space == 7 ? (0, 0) : Flag() ? (1, 0) : (0, 1);
                        depth = profile < 2 ? 8 : Pick(10, 12);
                    }
                    var slots = new[] { random.Next(8), random.Next(8), random.Next(8) };
                    var size = slotSizes[slots[random.Next(3)]];
                    if (key) size = (random.Next(1, 9000), random.Next(1, 3000));
                    else if (only) size = (Math.Max(1, size.Width - random.Next(9)), size.Height + random.Next(9));
                    else if (random.Next(3) == 0) size = (size.Width + 1, size.Height);   // perhaps no reference's
                    if (!key && !only && !slots.Any(s => 2 * size.Width >= slotSizes[s].Width && 2 * size.Height >= slotSizes[s].Height
                        && size.Width <= 16 * slotSizes[s].Width && size.Height <= 16 * slotSizes[s].Height)) size = slotSizes[slots[0]];
                    bool resets = key || only || resilient;
                    if (resets) { mask = new int[8]; data = new int[8, 4]; absolute = false; }
                    bool segments = Flag(), updateMap = segments && Flag(), updateData = segments && Flag(), temporal = updateMap && Flag();
                    if (updateData)
                    {
                        absolute = Flag();
                        mask = Enumerable.Range(0, 8).Select(_ => random.Next(16)).ToArray();
                        data = new int[8, 4];
                        for (int s = 0; s < 8; s++)
                        {
                            if ((mask[s] & 1) != 0) data[s, 0] = random.Next(-255, 256);
                            if ((mask[s] & 2) != 0) data[s, 1] = random.Next(-63, 64);
                            if ((mask[s] & 4) != 0) data[s, 2] = random.Next(4);
                        }
                    }
                    byte Probability() => (byte)(Flag() ? 255 : random.Next(1, 255));
                    bool deltas = Flag();
                    if (resets) { refDeltas = new[] { 1, 0, -1, -1 }; modeDeltas = new int[2]; }
                    if (deltas)
                    {
                        refDeltas = refDeltas.Select(d => Flag() ? d : random.Next(-63, 64)).ToArray();
                        modeDeltas = modeDeltas.Select(d => Flag() ? d : random.Next(-63, 64)).ToArray();
                    }
                    var (minCols, maxCols) = Vp9TileInfoParser.GetTileNBits((size.Width + 7) >> 3);
                    int baseQ = Pick(0, random.Next(256)), number = random.Next(4);
                    bool renderSame = Flag();
                    var h = new Vp9FrameInfo
                    {
                        Profile = profile, BitDepth = only && profile == 0 ? 8 : depth, FrameType = key ? 0 : 1, ShowFrame = show, ErrorResilient = resilient, IntraOnly = only,
                        ResetFrameContext = key || resilient ? 0 : random.Next(4),
                        ColorSpace = only && profile == 0 ? 1 : space, ColorRange = only && profile == 0 ? 0 : range, SubsamplingX = ssX, SubsamplingY = ssY,
                        RefreshFrameFlags = key ? 255 : random.Next(256), SignBias = new[] { 0, random.Next(2), random.Next(2), random.Next(2) },
                        Width = size.Width, Height = size.Height, RenderWidth = renderSame ? size.Width : random.Next(1, 65537), RenderHeight = renderSame ? size.Height : random.Next(1, 65537),
                        RefSizes = slots.Select(s => slotSizes[s]).ToArray(), AllowHighPrecisionMv = Flag(), InterpFilter = (Vp9Interp)random.Next(5),
                        RefreshFrameContext = !resilient && Flag(), FrameParallel = resilient || Flag(), FrameContextIdx = resets ? 0 : number, ContextResetIdx = resets ? number : 0,
                        LoopFilter = new Vp9LoopFilterInfo(random.Next(64), random.Next(8), deltas, deltas, refDeltas, modeDeltas),
                        BaseQIndex = baseQ, YDcDeltaQ = Pick(0, random.Next(-15, 16)), UvDcDeltaQ = Pick(0, random.Next(-15, 16)), UvAcDeltaQ = Pick(0, random.Next(-15, 16)),
                        Segmentation = new Vp9SegmentationInfo(segments, updateMap, updateData, temporal, absolute, Enumerable.Range(0, 7).Select(_ => Probability()).ToArray(),
                            Enumerable.Range(0, 3).Select(_ => temporal ? Probability() : (byte)255).ToArray(), mask, data),
                        Dequant = new short[8, 4], Log2TileCols = random.Next(minCols, maxCols + 1), Log2TileRows = random.Next(3),
                        FirstPartitionSize = random.Next(1, 65536),
                    };
                    if (key) keys++;
                    else if (only) intraOnly++;
                    else if (!h.RefSizes.Contains(size)) explicitSizes++;

                    var (bytes, lengthAt) = Vp9HeaderWriter.Write(h, slots, ref held);
                    alignments[lengthAt & 7] = true;
                    longest = Math.Max(longest, bytes.Length);
                    DeviceTransfer.Upload(onDevice.View, bytes);
                    compressedLength.View.CopyFromCPU(new long[] { h.FirstPartitionSize });
                    place(1, onDevice.View, compressedLength.View, headerLength.View, lengthAt, bytes.Length);
                    byte[] written = await onDevice.View.SubView(0, bytes.Length).CopyToHostAsync();
                    long told = (await headerLength.CopyToHostAsync())[0];
                    if (told != bytes.Length) failures.Add($"{tag}: the kernel says {told} bytes, the writer {bytes.Length}");
                    Vp9FrameInfo r;
                    try { r = reader.ReadFrame(written.Concat(new byte[h.FirstPartitionSize]).ToArray()); }
                    catch (Exception ex) { failures.Add($"{tag}: the reader threw {ex.GetType().Name}: {ex.Message}"); break; }
                    int before = failures.Count;
                    void Same<T>(string field, T wrote, T read)
                    {
                        if (!EqualityComparer<T>.Default.Equals(wrote, read)) failures.Add($"{tag}: {field} {read}, written {wrote}");
                    }
                    Same("profile", h.Profile, r.Profile);
                    Same("bit depth", h.BitDepth, r.BitDepth);
                    Same("frame type", h.FrameType, r.FrameType);
                    Same("shown", h.ShowFrame, r.ShowFrame);
                    Same("error resilient", h.ErrorResilient, r.ErrorResilient);
                    Same("intra-only", h.IntraOnly, r.IntraOnly && !key);
                    Same("context reset", h.ResetFrameContext, r.ResetFrameContext);
                    Same("colour space", h.ColorSpace, key || only ? r.ColorSpace : h.ColorSpace);
                    Same("colour range", h.ColorRange, key || only ? r.ColorRange : h.ColorRange);
                    Same("subsampling", (h.SubsamplingX, h.SubsamplingY), (r.SubsamplingX, r.SubsamplingY));
                    Same("stored slots", h.RefreshFrameFlags, r.RefreshFrameFlags);
                    Same("size", (h.Width, h.Height), (r.Width, r.Height));
                    Same("render size", (h.RenderWidth, h.RenderHeight), (r.RenderWidth, r.RenderHeight));
                    if (!key && !only)
                    {
                        Same("references", string.Join(",", slots.Select(s => reader.ReferenceMap[s])), string.Join(",", r.RefBuffers));
                        if (!resilient) Same("sign biases", string.Join(",", h.SignBias), string.Join(",", r.SignBias));   // decoders clear them
                        Same("high precision", h.AllowHighPrecisionMv, r.AllowHighPrecisionMv);
                        Same("filter", h.InterpFilter, r.InterpFilter);
                    }
                    Same("context kept", h.RefreshFrameContext, r.RefreshFrameContext);
                    Same("frame parallel", h.FrameParallel, r.FrameParallel);
                    Same("context", (h.FrameContextIdx, h.ContextResetIdx), (r.FrameContextIdx, resets ? r.ContextResetIdx : 0));
                    Same("filter level and sharpness", (h.LoopFilter.Level, h.LoopFilter.Sharpness), (r.LoopFilter.Level, r.LoopFilter.Sharpness));
                    Same("filter deltas on", deltas, r.LoopFilter.DeltaEnabled);
                    Same("filter deltas", string.Join(",", refDeltas.Concat(modeDeltas)), string.Join(",", r.LoopFilter.RefDeltas.Concat(r.LoopFilter.ModeDeltas)));
                    Same("quantizers", (h.BaseQIndex, h.YDcDeltaQ, h.UvDcDeltaQ, h.UvAcDeltaQ), (r.BaseQIndex, r.YDcDeltaQ, r.UvDcDeltaQ, r.UvAcDeltaQ));
                    var (a, b) = (h.Segmentation, r.Segmentation);
                    Same("segments", (a.Enabled, a.UpdateMap, a.UpdateData), (b.Enabled, b.UpdateMap, b.UpdateData));
                    if (updateMap)
                        Same("segment map", $"{a.TemporalUpdate} {string.Join(",", a.TreeProbs)} {string.Join(",", a.PredProbs)}", $"{b.TemporalUpdate} {string.Join(",", b.TreeProbs)} {string.Join(",", b.PredProbs)}");
                    if (segments)
                        Same("segment data", $"{a.AbsDelta} {string.Join(",", a.FeatureMask)} {string.Join(",", a.FeatureData.Cast<int>())}", $"{b.AbsDelta} {string.Join(",", b.FeatureMask)} {string.Join(",", b.FeatureData.Cast<int>())}");
                    Same("tiles", (h.Log2TileCols, h.Log2TileRows), (r.Log2TileCols, r.Log2TileRows));
                    Same("first partition", h.FirstPartitionSize, r.FirstPartitionSize);
                    Same("header bytes", bytes.Length, r.UncompressedHeaderBytes);
                    if (failures.Count > before) break;   // the frames after it would only repeat it
                    reader.FinishFrame();
                    for (int s = 0; s < 8; s++) if (((h.RefreshFrameFlags >> s) & 1) != 0) slotSizes[s] = size;
                }
            }
            if (alignments.Contains(false)) failures.Add($"the length never started at bit {Array.IndexOf(alignments, false)} of a byte: that way of the kernel is untested");
            if (intraOnly < 4 || explicitSizes < 4) failures.Add($"{intraOnly} intra-only frames, {explicitSizes} frames with a size of their own: too few");
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 headers written and read back: {4 * frames} frames ({keys} key, {intraOnly} intra-only, {explicitSizes} with a size of their own), at most {longest} bytes");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// Loop filter and quantizer deltas, strong enough that a block with the wrong one shows, some changing from frame to frame: our decoder and ffmpeg show the encoder's reconstruction, and
    /// the settings do something. The clip has blocks with the zero vector that are coded as such and others that are coded as NEARESTMV: the filter treats them differently.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_FilterAndQuantizerDeltas_DecodersAgree()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int frames = 7;
            var failures = new List<string>();
            var report = new List<string>();
            Vp9FilterOptions strong = new() { ReferenceDeltas = new[] { 20, -15, 10, 25 }, ModeDeltas = new[] { -20, 18 } },
                other = new() { Sharpness = 4, ReferenceDeltas = new[] { 20, 14, 10, -25 }, ModeDeltas = new[] { 9, 18 } },
                likeLibvpx = new() { ReferenceDeltas = new[] { 1, 0, -1, -1 } }, modesOnly = new() { ModeDeltas = new[] { 30, -30 } };
            var changing = new[] { null, strong, other, null, other, likeLibvpx, modesOnly };
            Vp9QuantizerDeltas finer = new(-15, -15, -15), mixed = new(15, -8, 7);
            var cases = new (string Name, int W, int H, int Q, int? Level, bool Adapt, bool IntraModes, Func<int, Vp9FilterOptions?> Filter, Func<int, Vp9QuantizerDeltas> Quantizer)[]
            {
                ("strong filter deltas", 288, 160, 80, 30, true, true, _ => strong, _ => default),
                ("strong filter deltas, twice", 70, 50, 80, 40, true, true, _ => strong, _ => default),
                ("filter deltas at chosen levels", 288, 160, 120, null, true, true, _ => modesOnly, _ => default),
                ("filter deltas that change", 144, 72, 80, 24, true, true, n => changing[n], _ => default),
                ("filter deltas, error resilient", 144, 72, 80, 24, false, true, n => n < 4 ? strong : likeLibvpx, _ => default),
                ("filter deltas, plain key frames", 144, 72, 80, 24, true, false, _ => strong, _ => default),
                ("quantizer deltas", 144, 72, 20, null, true, true, _ => null, n => n % 2 == 0 ? finer : mixed),
                ("quantizer deltas at the end", 70, 50, 250, null, true, true, _ => null, _ => mixed),
                ("both, lossless", 70, 50, 0, null, true, true, _ => strong, _ => mixed),
            };
            foreach (var (name, w, h, q, level, adapt, intraModes, filter, quantizer) in cases)
            {
                using var enc = new Vp9EncoderGpu(acc) { LoopFilterLevel = level, ErrorResilient = !adapt, IntraModes = intraModes, GoldenInterval = 2 };
                using var without = new Vp9EncoderGpu(acc) { LoopFilterLevel = level, ErrorResilient = !adapt, IntraModes = intraModes, GoldenInterval = 2 };
                using var dec = new Vp9DecoderGpu(acc);
                var expected = new List<byte[]>();
                var packets = new List<(byte[] Bytes, bool Key)>();
                int changed = 0, zero = 0, asNearest = 0, bytesWithout = 0;
                var levels = new List<int>();
                bool whole = true;
                for (int n = 0; n < frames && whole; n++)
                {
                    var (y, u, v) = Vp9AppearingPatchesFrame(w, h, n);
                    enc.Filter = filter(n);
                    enc.QuantizerDeltas = quantizer(n);
                    var (bytes, key) = await enc.EncodeFrameAsync(y, u, v, w, h, q);
                    var recon = await enc.ReadReconAsync();
                    levels.Add(enc.LastFilterLevel);
                    if (!key)
                    {
                        var (asZero, asOther) = await enc.ReadZeroVectorsAsync();
                        zero += asZero;
                        asNearest += asOther;
                    }
                    Vp9VideoFrame? shown = null;
                    try { shown = await dec.DecodePacketAsync(bytes); }
                    catch (Exception ex) { failures.Add($"{name} frame {n}: the decoder threw {ex.GetType().Name}: {ex.Message}"); whole = false; }
                    if (whole && (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon))) { failures.Add($"{name} frame {n}: decoder != encoder reconstruction"); whole = false; }
                    if (q == 0 && !recon.AsSpan().SequenceEqual(y.Concat(u).Concat(v).ToArray())) failures.Add($"{name} frame {n}: lossless, but not the source");
                    bytesWithout += (await without.EncodeFrameAsync(y, u, v, w, h, q)).Bytes.Length;
                    if (!(await without.ReadReconAsync()).AsSpan().SequenceEqual(recon)) changed++;
                    expected.Add(recon);
                    packets.Add((bytes, key));
                }
                if (whole && (q == 0 ? changed != 0 : changed < frames / 2)) failures.Add($"{name}: {changed} of {frames} frames differ from those without the settings");
                if (whole && w == 288 && (zero == 0 || asNearest == 0)) failures.Add($"{name}: {zero} blocks with the zero vector as ZEROMV, {asNearest} as another mode: the clip has to have both");
                string ffmpeg = "not run";
                if (whole && FfmpegOracle.IsAvailable())
                {
                    var file = new MemoryStream();
                    using (var mux = new WebMWriter(file, leaveOpen: true))
                    {
                        int track = mux.AddVideoTrack(new WebMVideoTrack { CodecId = "V_VP9", Width = w, Height = h, DefaultDurationNs = 62_500_000 });
                        for (int n = 0; n < packets.Count; n++) mux.WriteFrame(track, packets[n].Bytes, (1000L * n + 8) / 16, packets[n].Key, 63);   // 16 fps
                        mux.Finish();
                    }
                    var theirs = FfmpegOracle.DecodeVideoI420(file.ToArray(), ".webm", w, h);
                    ffmpeg = $"{theirs.Count} pictures";
                    if (theirs.Count != expected.Count) failures.Add($"{name}: ffmpeg shows {theirs.Count} pictures of {expected.Count}");
                    for (int n = 0; n < Math.Min(theirs.Count, expected.Count); n++)
                        if (!theirs[n].AsSpan().SequenceEqual(expected[n])) failures.Add($"{name}: ffmpeg's picture {n} is not the encoder's reconstruction");
                }
                report.Add($"{name}, {w}x{h} q{q}: {packets.Sum(p => p.Bytes.Length)} B (without {bytesWithout}), {changed} of {frames} frames differ, levels {string.Join(' ', levels)}, " +
                    $"zero vectors {zero} as ZEROMV, {asNearest} otherwise; ffmpeg {ffmpeg}");
            }
            using (var enc = new Vp9EncoderGpu(acc))
            {
                foreach (var bad in new Vp9FilterOptions[] { new() { ReferenceDeltas = new int[3] }, new() { ReferenceDeltas = new[] { 0, 64, 0, 0 } }, new() { ModeDeltas = new int[4] }, new() { ModeDeltas = new[] { -64, 0 } } })
                    await ThrowsAsync<ArgumentException>(() => { enc.Filter = bad; return Task.CompletedTask; }, "wrong filter deltas");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => { enc.Filter = new() { Sharpness = 8 }; return Task.CompletedTask; }, "a sharpness of 8");
                await ThrowsAsync<ArgumentOutOfRangeException>(() => { enc.QuantizerDeltas = new(UvAc: -16); return Task.CompletedTask; }, "a quantizer delta of -16");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 deltas, {frames} frames: " + string.Join(" | ", report));
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What key frames say of the colours and the size to show, inter frames too of the latter: our decoder's reader reads it, and the pictures are the same.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_ColoursAndRenderSize_AreInTheHeaders()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int w = 70, h = 50, frames = 3;
            var failures = new List<string>();
            using var plain = new Vp9EncoderGpu(acc);
            using var enc = new Vp9EncoderGpu(acc) { ColorSpace = Vp9ColorSpace.Bt709, FullRange = true, RenderSize = (1920, 1080) };
            using var dec = new Vp9DecoderGpu(acc);
            var reader = new Vp9HeaderReader();
            var packets = new List<byte[]>();
            for (int n = 0; n < frames; n++)
            {
                var (y, u, v) = Vp9AppearingPatchesFrame(w, h, n);
                await plain.EncodeFrameAsync(y, u, v, w, h, 80);
                var (bytes, _) = await enc.EncodeFrameAsync(y, u, v, w, h, 80);
                packets.Add(bytes);
                var recon = await enc.ReadReconAsync();
                if (!(await plain.ReadReconAsync()).AsSpan().SequenceEqual(recon)) failures.Add($"frame {n}: other pixels than without the settings");
                var read = reader.ReadFrame(bytes);
                if ((read.ColorSpace, read.ColorRange) != ((int)Vp9ColorSpace.Bt709, 1)) failures.Add($"frame {n}: colour space {read.ColorSpace}, range {read.ColorRange}");
                if ((read.Width, read.Height, read.RenderWidth, read.RenderHeight) != (w, h, 1920, 1080)) failures.Add($"frame {n}: {read.Width}x{read.Height} to show as {read.RenderWidth}x{read.RenderHeight}");
                reader.FinishFrame();
                var shown = await dec.DecodePacketAsync(bytes);
                if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) failures.Add($"frame {n}: decoder != encoder reconstruction");
            }
            await ThrowsAsync<ArgumentOutOfRangeException>(() => { enc.ColorSpace = Vp9ColorSpace.Reserved; return Task.CompletedTask; }, "the reserved colour space");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => { enc.RenderSize = (0, 10); return Task.CompletedTask; }, "a render width of 0");
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 colours and render size: {string.Join(" ", packets.Select(p => p.Length))} B");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A VP9 file's filter, quantizer, segment and probability settings: ffmpeg shows what our decoder does, and the next file knows nothing of them.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task VideoFileEncoder_Vp9_Settings()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            const int w = 144, h = 96, frames = 4;
            var clip = Enumerable.Range(0, frames).Select(n => Vp9AppearingPatchesFrame(w, h, n).Y.Select(p => p / 255f).ToArray()).ToList();
            using var encoder = new VideoFileEncoderGpu(acc);
            var failures = new List<string>();
            async Task<byte[]> EncodeAsync(string name, Vp9FilterOptions? filter = null, Vp9QuantizerDeltas quantizer = default, bool resilient = false, bool parallel = false, Vp9Segments? segments = null,
                int? bitrate = null)
            {
                byte[] file = await encoder.EncodeAsync(clip, w, h, 24, 1, null, new VideoFileEncodeOptions
                    { Codec = VideoCodec.Vp9, Container = VideoContainer.WebM, QIndex = 90, FrameChannels = 1, Vp9Filter = filter, Vp9QuantizerDeltas = quantizer,
                      Vp9ErrorResilient = resilient, Vp9FrameParallel = parallel, Vp9Segments = segments, VideoBitrate = bitrate });
                var pictures = new List<byte[]>();
                using (var dec = new Vp9DecoderGpu(acc))
                    await foreach (var f in dec.DecodeFileAsync(file)) pictures.Add(f.Planes);
                if (pictures.Count != frames) failures.Add($"{name}: {pictures.Count} pictures decoded, {frames} encoded");
                if (FfmpegOracle.IsAvailable())
                {
                    var theirs = FfmpegOracle.DecodeVideoI420(file, ".webm", w, h);
                    if (theirs.Count != frames) failures.Add($"{name}: ffmpeg decoded {theirs.Count} pictures");
                    for (int f = 0; f < Math.Min(theirs.Count, pictures.Count); f++)
                        if (!theirs[f].AsSpan().SequenceEqual(pictures[f])) failures.Add($"{name} frame {f}: ffmpeg's picture differs from ours");
                }
                return file;
            }
            byte[] plain = await EncodeAsync("default");
            byte[] filtered = await EncodeAsync("filter settings", new() { Sharpness = 3, ReferenceDeltas = new[] { 12, 0, -10, -10 }, ModeDeltas = new[] { -12, 12 } });
            byte[] finer = await EncodeAsync("a finer DC", null, new(YDc: -15, UvDc: -15));
            byte[] resilient = await EncodeAsync("error resilient", resilient: true);
            byte[] parallel = await EncodeAsync("frame parallel", parallel: true);
            // segment 1 is coarse: the left half of the picture, from frame 2 on the right one
            const int across = w / 16, positions = across * (h / 16);
            byte[] Map(int side) => Enumerable.Range(0, positions).Select(k => (byte)(k % across >= across / 2 == (side == 1) ? 1 : 0)).ToArray();
            using var one = acc.Allocate1D(Map(0));
            using var repeated = acc.Allocate1D(Enumerable.Range(0, frames).SelectMany(_ => Map(0)).ToArray());
            using var moving = acc.Allocate1D(Enumerable.Range(0, frames).SelectMany(f => Map(f < 2 ? 0 : 1)).ToArray());
            Vp9Segments Region(ArrayView1D<byte, Stride1D.Dense> map) => new() { Quantizer = new int?[] { null, 100 }, Map = map };
            byte[] region = await EncodeAsync("one segment map", segments: Region(one.View));
            byte[] sameRegion = await EncodeAsync("the same segment map for each frame", segments: Region(repeated.View));
            byte[] movingRegion = await EncodeAsync("a segment map for each frame", segments: Region(moving.View));
            byte[] adaptive = await EncodeAsync("adaptive quantization", segments: Vp9Segments.AdaptiveQuantization());
            byte[] again = await EncodeAsync("default again");
            if (region.Length >= plain.Length) failures.Add($"half of the picture at a coarser quantizer: {region.Length} B, without {plain.Length} B");
            if (!sameRegion.AsSpan().SequenceEqual(region)) failures.Add("one segment map for the clip and the same map for each frame give different files");
            if (movingRegion.AsSpan().SequenceEqual(region)) failures.Add("a segment map that changes gives the file of one that does not");
            if (adaptive.AsSpan().SequenceEqual(plain)) failures.Add("adaptive quantization changed nothing");
            if (filtered.AsSpan().SequenceEqual(plain)) failures.Add("the filter settings changed nothing");
            if (finer.AsSpan().SequenceEqual(plain)) failures.Add("the quantizer deltas changed nothing");
            if (resilient.AsSpan().SequenceEqual(plain) || parallel.AsSpan().SequenceEqual(plain) || resilient.AsSpan().SequenceEqual(parallel)) failures.Add("error resilient or frame parallel mode changed nothing");
            if (!again.AsSpan().SequenceEqual(plain)) failures.Add("the file after those with settings differs from the first one: the encoder kept something");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("sharpness 8", new() { Sharpness = 8 }), "a sharpness of 8");
            await ThrowsAsync<ArgumentException>(() => EncodeAsync("three deltas", new() { ReferenceDeltas = new int[3] }), "three reference deltas");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("delta 16", null, new(UvAc: 16)), "a quantizer delta of 16");
            await ThrowsAsync<ArgumentException>(() => EncodeAsync("short map", segments: Region(moving.View.SubView(0, positions + 1))), "a segment map of a picture and a byte");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => EncodeAsync("quantizer 300", segments: new() { Quantizer = new int?[] { 300 } }), "a segment's quantizer of 300");
            await ThrowsAsync<NotSupportedException>(() => EncodeAsync("absolute with a bitrate", segments: new() { Absolute = true, Quantizer = new int?[] { 30 } }, bitrate: 500_000), "absolute quantizers with a bitrate");
            Console.WriteLine($"[report] {acc.AcceleratorType}: VP9 file settings, {frames} frames {w}x{h} q90: default {plain.Length} B, filter settings {filtered.Length} B, a finer DC {finer.Length} B, error resilient {resilient.Length} B, frame parallel {parallel.Length} B, half of it coarser {region.Length} B, by turns {movingRegion.Length} B, adaptive quantization {adaptive.Length} B; ffmpeg {FfmpegVerdict(failures, "")}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
