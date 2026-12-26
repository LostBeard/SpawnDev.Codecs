// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// Kernels of the VP8 inter frame encoder (Vp8InterFrameEncoderGpu). The encoder keeps the decoder's own per-macroblock state
// (Vp8MbRecord records, Vp8MvRecord vectors) and writes the bitstream from it, so what it codes is what the decoder parses:
// the near vectors and mode contexts come from Vp8NearMvs, the vectors from Vp8MvWriter, the tables from Vp8FullTables.
//
// Frame (RFC 6386 sections 9, 19.2, 19.3; libvpx bitstream.c vp8_pack_bitstream, pack_inter_mode_mvs):
//   frame tag      3 bytes: inter frame (bit 0 = 1), the version, shown, first partition size
//   partition 0    the header: colour space / clamping (key frames only), the segments' data and map probabilities where they are
//                  sent, the loop filter's settings, the number of token partitions, the quantizer and its deltas, golden refreshed by this
//                  frame and copied to alt-ref or neither, sign biases 0, refresh_entropy_probs 1, refresh_last 1, the coefficient
//                  probability updates (ChooseProbsKernel), mb_no_coeff_skip 1 and its probability, prob_intra / prob_last / prob_gf, the
//                  luma / chroma mode and motion vector probability updates (ModeProbsKernel); then per macroblock in raster order:
//                  its segment (when the map is sent), mb_skip_coeff, is_inter_mb, the reference, the mode (ZEROMV / NEARESTMV /
//                  NEARMV / NEWMV with the vector relative to best_mv / SPLITMV), or an intra macroblock's modes
//   partitions 1+  the DCT tokens of the macroblocks with coefficients, on the frame's own probabilities (ChooseProbsKernel), 1 to 8
//                  partitions of every n-th macroblock row (TokenKernel, a thread each)
//
// Motion (V1b): the VP9 encoder's pyramid search (Vp9MotionSearchKernels: its 16x16 leaves are VP8 macroblocks) gives a
// full-pixel vector per macroblock; RefineKernel moves it by half, then quarter pixels, scoring each candidate on the
// decoder's own prediction (Vp8FullInterKernel.Sample). Vectors stay inside the frame plus 16 pixels, so the decoder never
// clamps them. ModesKernel codes each vector as ZEROMV, NEARESTMV or NEARMV where it is that vector, else NEWMV.

using ILGPU;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Kernels of <see cref="Vp8InterFrameEncoderGpu"/> (see the file header).</summary>
internal static class Vp8InterEncodeKernels
{
    /// <summary>The meta block slot HeaderKernel writes the frame's intra macroblock count to (no decoder kernel uses 79 .. 127; the encoder 106 .. 127).</summary>
    internal const int MetaIntraCount = 120;
    /// <summary>The meta slot of its SPLITMV macroblock count.</summary>
    internal const int MetaSplitCount = 123;
    /// <summary>The meta slots of its macroblock counts on golden and alt-ref.</summary>
    internal const int MetaGoldenCount = 124, MetaAltCount = 125;
    /// <summary>
    /// The meta slot (set by the host) of a frame that must send the segments' data and map: a key frame, new segments, or a decoder that
    /// does not hold this encoder's map; and the slot HeaderKernel writes whether it sent the map to.
    /// </summary>
    internal const int MetaSegmentRestart = 126, MetaSegmentMapSent = 127;
    /// <summary>
    /// The meta slots of the frame's own probabilities, which HeaderKernel counts and ModesKernel codes with: prob_skip_false, prob_intra,
    /// prob_last, prob_gf, the segment map tree's three.
    /// </summary>
    internal const int MetaProbs = 112;
    /// <summary>The meta slot (set by the host) of a frame that sends the loop filter's deltas, where it has some.</summary>
    internal const int MetaFilterRestart = 119;
    /// <summary>The meta slot of the stream's version (0 .. 3), which every frame's tag states.</summary>
    internal const int MetaVersion = 106;
    /// <summary>The meta slots of the five quantizer deltas in the header's order: Y1 DC, Y2 DC, Y2 AC, chroma DC, chroma AC.</summary>
    internal const int MetaQuantizerDeltas = 107;
    /// <summary>Meta slots of the picture's width and height (a key frame's header carries them).</summary>
    internal const int MetaWidth = 121, MetaHeight = 122;
    /// <summary>
    /// Meta slots set by the host: whether the frame is shown; a key frame's colour space bit | clamping type &lt;&lt; 1; its horizontal | vertical &lt;&lt; 2
    /// scale. What the frame does with the references and the probabilities is where the decoder has it (Vp8FullMeta.SignBiasGolden .. RefreshEntropy).
    /// </summary>
    internal const int MetaShow = 100, MetaKeyBits = 101, MetaScale = 102;
    /// <summary>The meta slot of a frame's SPLITMV macroblocks on golden and alt-ref.</summary>
    internal const int MetaOtherSplitCount = 103;

    /// <summary>
    /// The tables buffer: Vp8FullTables, then (from Vp8FullTables.Total) the block coder's constants, then the frame's coefficient
    /// probabilities (1056: what the decoder's context holds after this frame's updates, for the next frame too unless the frame says
    /// otherwise: refresh_entropy_probs), then the frame's update flags (1056, 0 / 1), then the estimate the decisions price their
    /// tokens with (1056: the probabilities this frame's inter residual alone would choose). ChooseProbsKernel writes the last three.
    /// </summary>
    internal const int ProbsAt = Vp8FullTables.Total + Vp8CoefBlockEncoderGpu.ConstsTotalBytes, FlagsAt = ProbsAt + 1056, EstAt = FlagsAt + 1056,
        ModeProbsAt = EstAt + 1056, TablesTotal = ModeProbsAt + 48;

    /// <summary>
    /// The adaptive probabilities of an inter frame's modes and vectors at <see cref="ModeProbsAt"/>, in the order of the decoder's context (Vp8FullContext from
    /// YMode on): four of the luma mode tree, three of the chroma mode tree, nineteen for a vector's row and its column. They persist from frame to frame
    /// like the coefficients'; the decisions are priced with the last frame's, <see cref="ModeProbsKernel"/> updates them.
    /// </summary>
    internal const int YModeSlot = 0, UvModeSlot = 4, MvSlot = 7, ModeSlots = MvSlot + 2 * Vp8FullContext.MvComponent;
    /// <summary>The counts of their 0s and 1s, behind the coefficients' in the counts buffer.</summary>
    internal const int ModeCountsAt = 2112, CountsTotal = ModeCountsAt + 2 * ModeSlots;

    /// <summary>
    /// One thread, the first of the kernels that write a frame's first partition (then <see cref="ModesKernel"/>, in inter frames <see cref="CountModesKernel"/> and
    /// <see cref="ModeProbsKernel"/>, <see cref="FirstPartitionKernel"/>): the frame's own
    /// probabilities and counts from the records into <paramref name="meta"/>, and the header's decisions into <paramref name="list"/>
    /// (<see cref="Vp8DecisionList"/>). <paramref name="tables"/>: <see cref="Vp8FullTables"/> and the frame's coefficient probabilities
    /// (<see cref="ProbsAt"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void HeaderKernel(Index1D i, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> meta, ArrayView<short> list,
        int mbCols, int mbRows, int qIndex, int keyFrame, int log2Parts)
    {
        if (i != 0) return;
        // prob_skip_false: how often a macroblock is NOT skipped (1 .. 255)
        int mbs = mbCols * mbRows, coded = 0, intra = 0, split = 0, golden = 0, alt = 0, otherSplit = 0;
        for (int k = 0; k < mbs; k++)
        {
            coded += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.Skip] == 0 ? 1 : 0;
            intra += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.RefFrame] == 0 ? 1 : 0;
            split += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.YMode] == Vp8MbRecord.SplitMv ? 1 : 0;
            golden += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.RefFrame] == 2 ? 1 : 0;
            alt += recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.RefFrame] == 3 ? 1 : 0;
            otherSplit += (recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.YMode] == Vp8MbRecord.SplitMv) & (recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.RefFrame] > 1) ? 1 : 0;
        }
        int probSkipFalse = (coded * 256 + mbs / 2) / mbs;
        probSkipFalse = probSkipFalse < 1 ? 1 : probSkipFalse > 255 ? 255 : probSkipFalse;
        // prob_intra: how often a macroblock is intra
        meta[MetaIntraCount] = intra;
        meta[MetaSplitCount] = split;
        meta[MetaGoldenCount] = golden;
        meta[MetaAltCount] = alt;
        meta[MetaOtherSplitCount] = otherSplit;
        // prob_last: how often an inter macroblock is on LAST; prob_gf: how often another one is on golden
        int probLast = Probability(mbs - intra - golden - alt, mbs - intra), probGolden = Probability(golden, golden + alt);
        int probIntra = (intra * 256 + mbs / 2) / mbs;
        probIntra = probIntra < 1 ? 1 : probIntra > 255 ? 255 : probIntra;
        // the segments (V4d): the map is sent when a macroblock's segment differs from the map sent last (a byte a macroblock behind the
        // records), its tree's probabilities from the segments' counts
        int segments = meta[Vp8FullMeta.SegEnabled], restart = meta[MetaSegmentRestart], sendMap = 0, seg0 = 0, seg1 = 0, seg2 = 0;
        if (segments != 0)
        {
            long sent = (long)mbs * Vp8MbRecord.Size;
            sendMap = restart;
            for (int k = 0; k < mbs; k++)
            {
                int seg = recs[(long)k * Vp8MbRecord.Size + Vp8MbRecord.Segment];
                sendMap |= seg != recs[sent + k] ? 1 : 0;
                recs[sent + k] = (byte)seg;
                seg0 += seg == 0 ? 1 : 0;
                seg1 += seg == 1 ? 1 : 0;
                seg2 += seg == 2 ? 1 : 0;
            }
        }
        meta[MetaSegmentMapSent] = sendMap;
        int probHigh = Probability(seg0 + seg1, mbs), prob1 = Probability(seg0, seg0 + seg1), prob3 = Probability(seg2, mbs - seg0 - seg1);
        meta[MetaProbs + 0] = probSkipFalse;
        meta[MetaProbs + 1] = probIntra;
        meta[MetaProbs + 2] = probLast;
        meta[MetaProbs + 3] = probGolden;
        meta[MetaProbs + 4] = probHigh;
        meta[MetaProbs + 5] = prob1;
        meta[MetaProbs + 6] = prob3;
        long pos = 1;
        // a key frame: the colour space, the clamping type
        if (keyFrame != 0)
        {
            Vp8DecisionList.PutValue(list, ref pos, meta[MetaKeyBits] & 1, 1);
            Vp8DecisionList.PutValue(list, ref pos, (meta[MetaKeyBits] >> 1) & 1, 1);
        }
        // segmentation: enabled; update_mb_segmentation_map, update_segment_feature_data; the data (mode: 1 absolute; four quantizers of 7
        // bits, four filter levels of 6, each with a present flag and a sign); the map's three tree probabilities (absent: 255)
        Vp8DecisionList.PutValue(list, ref pos, segments, 1);
        if (segments != 0)
        {
            Vp8DecisionList.PutValue(list, ref pos, sendMap, 1);
            Vp8DecisionList.PutValue(list, ref pos, restart, 1);
            if (restart != 0)
            {
                Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.SegAbs], 1);
                for (int k = 0; k < 4; k++) WriteOptionalSigned(list, ref pos, meta[Vp8FullMeta.SegQ + k], 7);
                for (int k = 0; k < 4; k++) WriteOptionalSigned(list, ref pos, meta[Vp8FullMeta.SegLf + k], 6);
            }
            if (sendMap != 0)
            {
                WriteTreeProbability(list, ref pos, probHigh);
                WriteTreeProbability(list, ref pos, prob1);
                WriteTreeProbability(list, ref pos, prob3);
            }
        }
        // loop filter: the type, the level PickLevelKernel chose (meta), the sharpness; whether reference and mode deltas apply, whether they are sent: each
        // (four, then four) a flag, 6 bits and a sign. A key frame sends those that are not 0, another frame all: the decoder may hold others
        Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.FilterType], 1);
        Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.FilterLevel], 6);
        Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.Sharpness], 3);
        int filterDeltas = meta[Vp8FullMeta.LfDeltaEnabled];
        Vp8DecisionList.PutValue(list, ref pos, filterDeltas, 1);
        if (filterDeltas != 0)
        {
            int send = meta[MetaFilterRestart];
            Vp8DecisionList.PutValue(list, ref pos, send, 1);
            if (send != 0)
                for (int k = 0; k < 8; k++)
                {
                    int delta = meta[Vp8FullMeta.RefLfDelta + k], present = (delta != 0) | (keyFrame == 0) ? 1 : 0;   // the mode deltas follow the reference deltas
                    Vp8DecisionList.PutValue(list, ref pos, present, 1);
                    if (present != 0)
                    {
                        Vp8DecisionList.PutValue(list, ref pos, delta < 0 ? -delta : delta, 6);
                        Vp8DecisionList.PutValue(list, ref pos, delta < 0 ? 1 : 0, 1);
                    }
                }
        }
        // log2 of the token partitions
        Vp8DecisionList.PutValue(list, ref pos, log2Parts, 2);
        // quantizer: the base index, then the y1 dc / y2 dc / y2 ac / uv dc / uv ac deltas
        Vp8DecisionList.PutValue(list, ref pos, qIndex, 7);
        for (int k = 0; k < 5; k++) WriteOptionalSigned(list, ref pos, meta[MetaQuantizerDeltas + k], 4);
        if (keyFrame == 0)
        {
            // refresh_golden, refresh_alt; what is copied to golden and to alt-ref (each only where the frame does not refresh it); their sign biases
            int refreshGolden = meta[Vp8FullMeta.RefreshGolden], refreshAlt = meta[Vp8FullMeta.RefreshAlt];
            Vp8DecisionList.PutValue(list, ref pos, refreshGolden, 1);
            Vp8DecisionList.PutValue(list, ref pos, refreshAlt, 1);
            if (refreshGolden == 0) Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.CopyToGolden], 2);
            if (refreshAlt == 0) Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.CopyToAlt], 2);
            Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.SignBiasGolden], 1);
            Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.SignBiasAlt], 1);
        }
        // refresh_entropy_probs; refresh_last (inter frames: a key frame refreshes every reference)
        Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.RefreshEntropy], 1);
        if (keyFrame == 0) Vp8DecisionList.PutValue(list, ref pos, meta[Vp8FullMeta.RefreshLast], 1);
        // the coefficient probability updates ChooseProbsKernel chose (4 x 8 x 3 x 11): the flag, then the new probability
        for (int k = 0; k < 1056; k++)
        {
            int flag = tables[FlagsAt + k];
            Vp8DecisionList.Put(list, ref pos, flag, tables[Vp8FullTables.UpdateCoef + k]);
            if (flag != 0) Vp8DecisionList.PutValue(list, ref pos, tables[ProbsAt + k], 8);
        }
        // mb_no_coeff_skip 1 and prob_skip_false; prob_intra, prob_last, prob_gf
        Vp8DecisionList.PutValue(list, ref pos, 1, 1);
        Vp8DecisionList.PutValue(list, ref pos, probSkipFalse, 8);
        if (keyFrame == 0)
        {
            Vp8DecisionList.PutValue(list, ref pos, probIntra, 8);
            Vp8DecisionList.PutValue(list, ref pos, probLast, 8);
            Vp8DecisionList.PutValue(list, ref pos, probGolden, 8);
            // the mode and vector probability updates end the header: ModeProbsKernel appends them, once the modes are counted
        }
        list[0] = (short)(pos - 1);
    }

    /// <summary>
    /// Thread = one macroblock: the decisions of its mode info (its segment where the frame sends the map, the modes, the vectors) into its
    /// region of <paramref name="list"/> (<see cref="Vp8DecisionList"/>). Every neighbour is final, so no macroblock waits for another.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ModesKernel(Index1D index, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<int> meta, ArrayView<short> list,
        int mbCols, int mbRows, int keyFrame)
    {
        int mb = index, mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        long start = Vp8DecisionList.At(mb + 1), pos = start + 1;
        if (meta[MetaSegmentMapSent] != 0)
        {
            int seg = recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.Segment];
            Vp8DecisionList.Put(list, ref pos, seg >> 1, meta[MetaProbs + 4]);
            Vp8DecisionList.Put(list, ref pos, seg & 1, meta[MetaProbs + (seg < 2 ? 5 : 6)]);
        }
        if (keyFrame != 0) WriteKeyMacroblock(list, ref pos, tables, recs, mbRow, mbCol, mbCols, meta[MetaProbs + 0]);
        else
            WriteMacroblock(list, ref pos, tables, recs, mvs, mbRow, mbCol, mbCols, mbRows, meta[MetaProbs + 0], meta[MetaProbs + 1], meta[MetaProbs + 2],
                meta[MetaProbs + 3], meta[Vp8FullMeta.SignBiasGolden] | (meta[Vp8FullMeta.SignBiasAlt] << 1));
        list[start] = (short)(pos - start - 1);
    }

    /// <summary>Thread = one macroblock: the adaptive decisions of its region of <paramref name="list"/> added to <paramref name="counts"/> (at <see cref="ModeCountsAt"/>, cleared before).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CountModesKernel(Index1D index, ArrayView<short> list, ArrayView<int> counts)
    {
        long start = Vp8DecisionList.At(index + 1);
        int count = list[start];
        for (int k = 1; k <= count; k++)
        {
            int decision = list[start + k], slot = (decision >> 1) - Vp8DecisionList.Adaptive;
            if (slot >= 0) Atomic.Add(ref counts[ModeCountsAt + slot * 2 + (decision & 1)], 1);
        }
    }

    /// <summary>
    /// One thread: an inter frame's mode and vector probabilities from <paramref name="counts"/>, where the bits they save exceed the update's, into
    /// <see cref="ModeProbsAt"/>, and their updates to the end of the header's region of <paramref name="list"/>: a flag and all four luma mode
    /// probabilities, a flag and all three chroma ones, a flag for each of the 38 vector probabilities and its upper seven bits.
    /// <paramref name="update"/> 0: none.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ModeProbsKernel(Index1D i, ArrayView<byte> tables, ArrayView<int> counts, ArrayView<int> cost, ArrayView<short> list, int update)
    {
        if (i != 0) return;
        long pos = 1 + list[0];
        for (int tree = 0; tree < 2; tree++)
        {
            int first = tree == 0 ? YModeSlot : UvModeSlot, end = tree == 0 ? UvModeSlot : MvSlot;
            long saved = 0;
            for (int s = first; s < end; s++)
            {
                int c0 = counts[ModeCountsAt + 2 * s], c1 = counts[ModeCountsAt + 2 * s + 1];
                if (c0 + c1 > 0) saved += CountsCost(cost, c0, c1, tables[ModeProbsAt + s]) - CountsCost(cost, c0, c1, Probability(c0, c0 + c1));
            }
            int change = (update != 0) & (saved > (end - first) * 8 * 256) ? 1 : 0;
            Vp8DecisionList.PutValue(list, ref pos, change, 1);
            if (change != 0)
                for (int s = first; s < end; s++)
                {
                    int c0 = counts[ModeCountsAt + 2 * s], c1 = counts[ModeCountsAt + 2 * s + 1];
                    int p = c0 + c1 > 0 ? Probability(c0, c0 + c1) : tables[ModeProbsAt + s];
                    tables[ModeProbsAt + s] = (byte)p;
                    Vp8DecisionList.PutValue(list, ref pos, p, 8);
                }
        }
        for (int s = MvSlot; s < ModeSlots; s++)
        {
            int c0 = counts[ModeCountsAt + 2 * s], c1 = counts[ModeCountsAt + 2 * s + 1], upd = tables[Vp8FullTables.MvUpdate + s - MvSlot];
            // a 7-bit value x is the probability 2x (0: 1): the two next to the counts' own
            int x = Probability(c0, c0 + c1) >> 1, y = x < 127 ? x + 1 : x;
            long costX = CountsCost(cost, c0, c1, x != 0 ? 2 * x : 1), costY = CountsCost(cost, c0, c1, 2 * y);
            if (costY < costX) { x = y; costX = costY; }
            long saved = CountsCost(cost, c0, c1, tables[ModeProbsAt + s]) - costX, price = cost[256 - upd] - cost[upd] + 7 * 256;
            int change = (update != 0) & (saved > price) ? 1 : 0;
            Vp8DecisionList.Put(list, ref pos, change, upd);
            if (change != 0)
            {
                tables[ModeProbsAt + s] = (byte)(x != 0 ? 2 * x : 1);
                Vp8DecisionList.PutValue(list, ref pos, x, 7);
            }
        }
        list[0] = (short)(pos - 1);
    }

    /// <summary>What <paramref name="zeros"/> 0s and <paramref name="ones"/> 1s cost in 1/256 bits on probability <paramref name="p"/> (of a 0).</summary>
    private static long CountsCost(ArrayView<int> cost, int zeros, int ones, int p) => (long)zeros * cost[p] + (long)ones * cost[256 - p];

    /// <summary>
    /// A bool encoder is one thread, so its launches are bounded by work, not by the picture: the macroblocks a launch codes of each token
    /// partition, and the regions of the decision list a launch codes of the first one. A launch over a whole frame grows with the picture and
    /// the quantizer until a slow GPU cannot finish it within the OS watchdog's limit.
    /// </summary>
    public const int MbsPerLaunch = 16, RegionsPerLaunch = 64;

    /// <summary>
    /// outLen: the first partition's length, the token partitions' (<see cref="Lengths"/> in all), then each one's bool encoder between two
    /// launches (<see cref="CoderAt"/>, the first partition's last).
    /// </summary>
    public const int Lengths = 9, OutLenInts = Lengths + Lengths * CoderInts;
    private const int CoderInts = 4;   // Vp8BoolEncoderGpu.Save

    private static long CoderAt(int coder) => Lengths + coder * CoderInts;

    /// <summary>
    /// One thread: <paramref name="regions"/> regions of <paramref name="list"/> from <paramref name="first"/> on (0 the header's decisions, then a
    /// region per macroblock) through the bool encoder into the first partition, at 0 in <paramref name="scratch"/>; the adaptive probabilities
    /// from <paramref name="tables"/>.
    /// <paramref name="finish"/> != 0, the last launch: ends the partition, its length to outLen[0].
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FirstPartitionKernel(Index1D i, ArrayView<byte> tables, ArrayView<short> list, ArrayView<byte> scratch, ArrayView<int> outLen,
        int macroblocks, int p1At, int first, int regions, int finish)
    {
        if (i != 0) return;
        var p0 = scratch.SubView(0, p1At);
        var bw = Vp8BoolEncoderGpu.Init();
        if (first != 0) bw = Vp8BoolEncoderGpu.Load(outLen, CoderAt(Lengths - 1));
        int last = first + regions;
        last = last < macroblocks + 1 ? last : macroblocks + 1;
        for (int region = first; region < last; region++)
        {
            long start = Vp8DecisionList.At(region);
            int count = list[start];
            for (int k = 1; k <= count; k++)
            {
                int decision = list[start + k], p = decision >> 1;
                if (p >= Vp8DecisionList.Adaptive) p = tables[ModeProbsAt + p - Vp8DecisionList.Adaptive];
                Vp8BoolEncoderGpu.EncodeBool(ref bw, p0, decision & 1, p);
            }
        }
        if (finish != 0)
        {
            Vp8BoolEncoderGpu.Stop(ref bw, p0);
            outLen[0] = (int)bw.OutLen;
        }
        else Vp8BoolEncoderGpu.Save(outLen, CoderAt(Lengths - 1), ref bw);
    }

    /// <summary>The bytes before a frame's first partition: the tag, and a key frame's start code and size.</summary>
    public static int HeadBytes(bool keyFrame) => keyFrame ? 10 : 3;

    /// <summary>
    /// One thread: what a frame holds besides its partitions, from their lengths in <paramref name="outLen"/>: the tag (and a key frame's start code
    /// and size) at 0 in <paramref name="output"/>, and behind the first partition the sizes of the token partitions but the last.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void FrameHeadKernel(Index1D i, ArrayView<byte> output, ArrayView<int> outLen, ArrayView<int> meta, int keyFrame, int log2Parts)
    {
        if (i != 0) return;
        // frame tag (little endian): bit 0 = 0 key / 1 inter frame, bits 1..3 the version, bit 4 shown, bits 5..23 the first
        // partition's size; a key frame then the start code 9D 01 2A and the width and height (14 bits each, the scale above them)
        int first = outLen[0], tag = (keyFrame != 0 ? 0 : 1) | (meta[MetaVersion] << 1) | (meta[MetaShow] << 4) | (first << 5);
        output[0] = (byte)tag;
        output[1] = (byte)(tag >> 8);
        output[2] = (byte)(tag >> 16);
        int head = 3;
        if (keyFrame != 0)
        {
            int width = meta[MetaWidth] | ((meta[MetaScale] & 3) << 14), height = meta[MetaHeight] | ((meta[MetaScale] >> 2) << 14);
            output[3] = 0x9D; output[4] = 0x01; output[5] = 0x2A;
            output[6] = (byte)width; output[7] = (byte)(width >> 8);
            output[8] = (byte)height; output[9] = (byte)(height >> 8);
            head = 10;
        }
        // 3 bytes each, little endian
        int at = head + first;
        for (int p = 0; p < (1 << log2Parts) - 1; p++)
        {
            int size = outLen[1 + p];
            output[at + p * 3] = (byte)size;
            output[at + p * 3 + 1] = (byte)(size >> 8);
            output[at + p * 3 + 2] = (byte)(size >> 16);
        }
    }

    /// <summary>Thread = one byte: a partition from <paramref name="scratch"/> to its place in the frame.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CopyBytesKernel(Index1D i, ArrayView<byte> scratch, ArrayView<byte> output, int from, int to) => output[to + i] = scratch[from + i];

    /// <summary>
    /// Thread = one token partition (of 2^<paramref name="log2Parts"/>): the tokens of the macroblocks <paramref name="first"/> to
    /// <paramref name="first"/> + <paramref name="macroblocks"/> of its own rows (every 2^log2Parts-th from its own on), into
    /// <paramref name="scratch"/> at p1At + part * partBytes; <paramref name="finish"/> != 0, the last launch: ends the partition, its length to
    /// outLen[1 + part]. The coded macroblocks' blocks (Y2, 16 luma, 4 U, 4 V) in
    /// raster order, each with the above / left "has coefficients" contexts a decoder has there (Vp8FullTokenKernel): they come from the
    /// neighbours' levels (<see cref="NeighbourContexts"/>), all final by now, so no partition waits for the row above in another one.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void TokenKernel(Index1D index, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<short> coeffs, ArrayView<byte> scratch,
        ArrayView<int> outLen, int mbCols, int mbRows, int log2Parts, int p1At, int partBytes, int first, int macroblocks, int finish)
    {
        int part = index;
        var p = scratch.SubView((long)p1At + (long)part * partBytes, partBytes);
        var blockConsts = tables.SubView(Vp8FullTables.Total, Vp8CoefBlockEncoderGpu.ConstsTotalBytes);
        var tw = Vp8BoolEncoderGpu.Init();
        if (first != 0) tw = Vp8BoolEncoderGpu.Load(outLen, CoderAt(part));
        // the partitions have the same number of rows, or one less from some partition on
        int own = ((mbRows - part + (1 << log2Parts) - 1) >> log2Parts) * mbCols, last = first + macroblocks;
        last = last < own ? last : own;
        for (int k = first; k < last; k++)
        {
            int row = k / mbCols, mbCol = k - row * mbCols, mbRow = part + (row << log2Parts);
            if (recs[((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size + Vp8MbRecord.Skip] == 0)
                WriteTokens(ref tw, p, tables, recs, coeffs, blockConsts, mbCols, mbRow, mbCol);
        }
        if (finish != 0)
        {
            Vp8BoolEncoderGpu.Stop(ref tw, p);
            outLen[1 + part] = (int)tw.OutLen;
        }
        else Vp8BoolEncoderGpu.Save(outLen, CoderAt(part), ref tw);
    }

    /// <summary>
    /// One key frame macroblock's mode info (vp8_kfwrite_ymode, write_bmode with the kf_bmode_prob[above][left] contexts, the
    /// uv mode): mb_skip_coeff, the luma mode on kf_ymode_tree {-B_PRED, 2, 4, 6, -DC, -V, -H, -TM}, B_PRED's sixteen sub-block
    /// modes each with the sub-block modes above and to its left as context (across the macroblock edge: the neighbour's bottom row
    /// / right column, B_DC outside the frame; a 16x16 macroblock's are the modes it implies), the chroma mode on its tree: the
    /// inverse of the decoder's Vp8FullModeKernel key frame branch.
    /// </summary>
    private static void WriteKeyMacroblock(ArrayView<short> list, ref long pos, ArrayView<byte> tables, ArrayView<byte> recs,
        int mbRow, int mbCol, int mbCols, int probSkipFalse)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        Vp8DecisionList.Put(list, ref pos, recs[rec + Vp8MbRecord.Skip], probSkipFalse);
        int y = recs[rec + Vp8MbRecord.YMode];
        Vp8DecisionList.Put(list, ref pos, y == Vp8MbRecord.BPred ? 0 : 1, tables[Vp8FullTables.KfY + 0]);
        if (y != Vp8MbRecord.BPred)
        {
            Vp8DecisionList.Put(list, ref pos, y <= 1 ? 0 : 1, tables[Vp8FullTables.KfY + 1]);
            if (y <= 1) Vp8DecisionList.Put(list, ref pos, y, tables[Vp8FullTables.KfY + 2]);       // DC 0, V 1
            else Vp8DecisionList.Put(list, ref pos, y - 2, tables[Vp8FullTables.KfY + 3]);          // H 0, TM 1
        }
        else
        {
            for (int i = 0; i < 16; i++)
            {
                int sr = i >> 2, sc = i & 3, above = 0, left = 0;
                if (sr > 0) above = recs[rec + Vp8MbRecord.BModes + (sr - 1) * 4 + sc];
                else if (mbRow > 0) above = recs[rec - (long)mbCols * Vp8MbRecord.Size + Vp8MbRecord.BModes + 12 + sc];
                if (sc > 0) left = recs[rec + Vp8MbRecord.BModes + sr * 4 + sc - 1];
                else if (mbCol > 0) left = recs[rec - Vp8MbRecord.Size + Vp8MbRecord.BModes + sr * 4 + 3];
                WriteBMode(list, ref pos, tables, Vp8FullTables.KfB + (above * 10 + left) * 9, recs[rec + Vp8MbRecord.BModes + i]);
            }
        }
        int uv = recs[rec + Vp8MbRecord.UvMode];
        Vp8DecisionList.Put(list, ref pos, uv == 0 ? 0 : 1, tables[Vp8FullTables.KfUv + 0]);
        if (uv != 0)
        {
            Vp8DecisionList.Put(list, ref pos, uv == 1 ? 0 : 1, tables[Vp8FullTables.KfUv + 1]);
            if (uv != 1) Vp8DecisionList.Put(list, ref pos, uv - 2, tables[Vp8FullTables.KfUv + 2]);
        }
    }

    /// <summary>
    /// Thread = one macroblock: the token tree decisions of its blocks, with the decoder's contexts (as TokenKernel writes them),
    /// added to <paramref name="counts"/> (cleared before): a 0 and a 1 count per coefficient probability, (type * 264 + band * 33 +
    /// ctx * 11 + node) * 2 + bit. The contexts come from the levels of the macroblocks above and to the left
    /// (<see cref="NeighbourContexts"/>), so every macroblock counts at once; the sums do not depend on the order.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CountTokensKernel(Index1D index, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<short> coeffs, ArrayView<int> counts, int mbCols)
    {
        int mb = index;
        long rec = (long)mb * Vp8MbRecord.Size, cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        if (recs[rec + Vp8MbRecord.Skip] == 0)
        {
            var consts = tables.SubView(Vp8FullTables.Total, Vp8CoefBlockEncoderGpu.ConstsTotalBytes);
            bool hasY2 = HasY2(recs[rec + Vp8MbRecord.YMode]);
            int ctx = NeighbourContexts(coeffs, recs, mbCols, mb / mbCols, mb % mbCols);
            for (int b = hasY2 ? 0 : 1; b < 25; b++)
            {
                BlockOf(b, hasY2, out int type, out int first, out int ai, out int li, out int block);
                int nonZero = CountBlock(counts, type * 264, consts, ((ctx >> ai) & 1) + ((ctx >> (LeftCtx + li)) & 1), first, coeffs, cBase + block * 16);
                ctx = SetContext(ctx, ai, li, nonZero);
            }
        }
    }

    /// <summary>
    /// Thread = one of the 1056 coefficient probabilities (V4a). Starting from the default (<paramref name="reset"/>: a key frame, or the
    /// first frame after SetReference) or from the last frame's (the tables' tail), it gets a new value (the ratio of
    /// <paramref name="counts"/>' 0s) where the bits that saves exceed the update's cost (its flag at UpdateCoef plus 8 bits). The
    /// probability and its flag go to the tables' tail (<see cref="ProbsAt"/>, <see cref="FlagsAt"/>); with <paramref name="estimate"/>
    /// only the decisions' token price does (<see cref="EstAt"/>). <paramref name="cost"/>: the cost of a bool in 1/256 bits by
    /// probability (256 ints, vp8_prob_cost).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ChooseProbsKernel(Index1D index, ArrayView<byte> tables, ArrayView<int> counts, ArrayView<int> cost, int reset, int estimate)
    {
        int k = index, c0 = counts[2 * k], c1 = counts[2 * k + 1], n = c0 + c1;
        int old = (reset != 0) & (estimate == 0) ? tables[Vp8FullTables.DefaultCoef + k] : tables[ProbsAt + k];
        int np = Probability(c0, n), upd = tables[Vp8FullTables.UpdateCoef + k];
        long saved = (long)c0 * (cost[old] - cost[np]) + (long)c1 * (cost[256 - old] - cost[256 - np]);
        long update = cost[256 - upd] - cost[upd] + 8 * 256;   // the flag's 1 instead of 0, and the 8-bit value
        bool change = (n > 0) & (np != old) & (saved > update);
        byte p = (byte)(change ? np : old);
        if (estimate != 0) tables[EstAt + k] = p;
        else
        {
            tables[ProbsAt + k] = p;
            tables[FlagsAt + k] = (byte)(change ? 1 : 0);
        }
    }

    /// <summary>
    /// Block <paramref name="b"/> of a macroblock in WriteTokens' order (0 Y2, 1 .. 16 luma, 17 .. 24 chroma): its coefficient type, first
    /// coded coefficient, contexts above and to the left, and its place in the macroblock's levels (in blocks).
    /// </summary>
    private static void BlockOf(int b, bool hasY2, out int type, out int first, out int ai, out int li, out int block)
    {
        int k = b - 1, j = b - 17, plane = (j >> 2) & 1, jj = j & 3;
        bool y2 = b == 0, luma = b < 17;
        type = y2 ? 1 : luma ? (hasY2 ? 0 : 3) : 2;
        first = !y2 & luma & hasY2 ? 1 : 0;
        ai = y2 ? 8 : luma ? k & 3 : 4 + plane * 2 + (jj & 1);
        li = y2 ? 8 : luma ? k >> 2 : 4 + plane * 2 + (jj >> 1);
        block = y2 ? 24 : luma ? k : 16 + j;
    }

    /// <summary>
    /// The token tree decisions a level of magnitude <paramref name="a"/> takes after "not the end of the block" (vp8_coef_tree), up to six
    /// of them in five bits each, the first in the lowest: node &lt;&lt; 1 | bit, the node (1 .. 10) being the probability's place in its row.
    /// 0 ends the list. As a value, not as branches: WebGPU's compiler repeats a loop body at every early exit.
    /// </summary>
    private static int TokenPath(int a)
    {
        const int Two = 3 | 5 << 5, Small = Two | 6 << 10, Large = Two | 7 << 10;   // non-zero, over 1; to 4; over 4
        int cat = a <= 18 ? 0 : a <= 34 ? 1 : a <= 66 ? 2 : 3, high = cat >> 1;   // DCT_CAT3 .. 6
        return a == 0 ? 2
            : a == 1 ? 3 | 4 << 5
            : a == 2 ? Small | 8 << 15
            : a <= 4 ? Small | 9 << 15 | (a == 3 ? 10 : 11) << 20
            : a <= 10 ? Large | 12 << 15 | (a <= 6 ? 14 : 15) << 20
            : Large | 13 << 15 | (16 + high) << 20 | (18 + 2 * high + (cat & 1)) << 25;
    }

    /// <summary>The bits of fixed cost a level of magnitude <paramref name="a"/> takes: its sign and its category's extra bits.</summary>
    private static int TokenExtraBits(int a)
        => a == 0 ? 0 : a <= 4 ? 1 : a <= 6 ? 2 : a <= 10 ? 3 : a <= 18 ? 4 : a <= 34 ? 5 : a <= 66 ? 6 : 12;

    /// <summary>One past the last non-zero level of a block in scan order, from <paramref name="first"/> on; 0 if there is none.</summary>
    private static int EndOfBlock(ArrayView<byte> consts, ArrayView<short> coeffs, long at, int first)
    {
        int eob = 0;
        for (int scan = first; scan < 16; scan++) eob = coeffs[at + consts[Vp8CoefBlockEncoderGpu.ZigzagOffset + scan]] != 0 ? scan + 1 : eob;
        return eob;
    }

    /// <summary>
    /// The token tree decisions of one block (raster levels at coeffs[at ..], contexts and bands as Vp8CoefBlockEncoderGpu.Encode walks
    /// them) counted into counts[(typeAt + band * 33 + ctx * 11 + node) * 2 + bit]; the fixed-probability bits (sign, extra bits) are not
    /// counted. Mirrors Encode's walk exactly: a drift would only make the probabilities worse, never the stream wrong (FrameKernel
    /// codes with whatever probabilities ChooseProbsKernel chose). Returns 1 if the block has coefficients, else 0.
    /// </summary>
    private static int CountBlock(ArrayView<int> counts, int typeAt, ArrayView<byte> consts, int ctx, int first, ArrayView<short> coeffs, long at)
    {
        int eob = EndOfBlock(consts, coeffs, at, first);
        int row = typeAt + consts[Vp8CoefBlockEncoderGpu.BandsOffset + first] * 33 + ctx * 11;
        Atomic.Add(ref counts[row * 2 + (eob > first ? 1 : 0)], 1);
        for (int n = first + 1; n <= eob; n++)
        {
            int v = coeffs[at + consts[Vp8CoefBlockEncoderGpu.ZigzagOffset + (n - 1)]], a = v < 0 ? -v : v;
            for (int path = TokenPath(a); path != 0; path >>= 5) Atomic.Add(ref counts[row * 2 + (path & 31)], 1);
            row = typeAt + consts[Vp8CoefBlockEncoderGpu.BandsOffset + n] * 33 + (a > 1 ? 2 : a) * 11;
            // whether the block goes on, asked after a non-zero level only
            if ((a != 0) & (n < 16)) Atomic.Add(ref counts[row * 2 + (n == eob ? 0 : 1)], 1);
        }
        return eob > first ? 1 : 0;
    }

    /// <summary>Thread = one macroblock: its inter cost "infinite" (a key frame: every macroblock intra).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void AllIntraKernel(Index1D mb, ArrayView<long> costs) => costs[mb] = long.MaxValue;

    /// <summary>
    /// One of the 1056 coefficient probabilities back to its default, in the base (ProbsAt) and the decisions' estimate (EstAt): the
    /// decoder's state after a key frame (one dispatch for both regions); the first threads also reset a mode or vector probability each.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResetProbsKernel(Index1D k, ArrayView<byte> tables)
    {
        byte d = tables[Vp8FullTables.DefaultCoef + k];
        tables[ProbsAt + k] = d;
        tables[EstAt + k] = d;
        if (k < ModeSlots) tables[ModeProbsAt + k] = tables[k < MvSlot ? Vp8FullTables.DefaultYMode + k : Vp8FullTables.DefaultMv + k - MvSlot];
    }

    /// <summary>A header value that may be absent (0): the present flag, <paramref name="bits"/> bits of magnitude, the sign (Vp8BdOps.OptionalSigned's inverse).</summary>
    private static void WriteOptionalSigned(ArrayView<short> list, ref long pos, int v, int bits)
    {
        Vp8DecisionList.PutValue(list, ref pos, v != 0 ? 1 : 0, 1);
        if (v != 0)
        {
            Vp8DecisionList.PutValue(list, ref pos, v < 0 ? -v : v, bits);
            Vp8DecisionList.PutValue(list, ref pos, v < 0 ? 1 : 0, 1);
        }
    }

    /// <summary>A segment tree probability: absent when it is 255.</summary>
    private static void WriteTreeProbability(ArrayView<short> list, ref long pos, int p)
    {
        Vp8DecisionList.PutValue(list, ref pos, p != 255 ? 1 : 0, 1);
        if (p != 255) Vp8DecisionList.PutValue(list, ref pos, p, 8);
    }

    /// <summary>The probability of a 0 (1 .. 255) for <paramref name="zeros"/> of <paramref name="total"/> bools; 128 for none.</summary>
    private static int Probability(int zeros, int total)
    {
        if (total <= 0) return 128;
        int p = (zeros * 256 + total / 2) / total;
        return p < 1 ? 1 : p > 255 ? 255 : p;
    }

    /// <summary>One inter macroblock's mode info (pack_inter_mode_mvs): mb_skip_coeff, is_inter_mb, the reference, its mode and vector.</summary>
    private static void WriteMacroblock(
        ArrayView<short> list, ref long pos, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs,
        int mbRow, int mbCol, int mbCols, int mbRows, int probSkipFalse, int probIntra, int probLast, int probGolden, int signBias)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        long mvb = ((long)mbRow * mbCols + mbCol) * Vp8MvRecord.Stride;
        Vp8DecisionList.Put(list, ref pos, recs[rec + Vp8MbRecord.Skip], probSkipFalse);
        if (recs[rec + Vp8MbRecord.RefFrame] == 0)
        {
            // an intra macroblock: is_inter_mb 0, the 16x16 mode on vp8_ymode_tree {-DC, 2, 4, 6, -V, -H, -TM, -B_PRED} and the chroma
            // mode on vp8_uv_mode_tree, with the frame's own probabilities
            Vp8DecisionList.Put(list, ref pos, 0, probIntra);
            int y = recs[rec + Vp8MbRecord.YMode], uv = recs[rec + Vp8MbRecord.UvMode];
            Vp8DecisionList.PutAdaptive(list, ref pos, y == 0 ? 0 : 1, YModeSlot + 0);
            if (y != 0)
            {
                Vp8DecisionList.PutAdaptive(list, ref pos, y <= 2 ? 0 : 1, YModeSlot + 1);
                if (y <= 2) Vp8DecisionList.PutAdaptive(list, ref pos, y - 1, YModeSlot + 2);   // V 0, H 1
                else Vp8DecisionList.PutAdaptive(list, ref pos, y - 3, YModeSlot + 3);         // TM 0, B_PRED 1
            }
            // B_PRED: the sixteen sub-block modes on vp8_bmode_tree with the fixed inter-frame vp8_bmode_prob
            if (y == Vp8MbRecord.BPred)
                for (int k = 0; k < 16; k++) WriteBMode(list, ref pos, tables, Vp8FullTables.BMode, recs[rec + Vp8MbRecord.BModes + k]);
            Vp8DecisionList.PutAdaptive(list, ref pos, uv == 0 ? 0 : 1, UvModeSlot + 0);
            if (uv != 0)
            {
                Vp8DecisionList.PutAdaptive(list, ref pos, uv == 1 ? 0 : 1, UvModeSlot + 1);
                if (uv != 1) Vp8DecisionList.PutAdaptive(list, ref pos, uv - 2, UvModeSlot + 2);   // H 0, TM 1
            }
            return;
        }
        Vp8DecisionList.Put(list, ref pos, 1, probIntra);   // inter
        int reference = recs[rec + Vp8MbRecord.RefFrame];         // 1 LAST, 2 golden, 3 alt-ref
        Vp8DecisionList.Put(list, ref pos, reference == 1 ? 0 : 1, probLast);
        if (reference != 1) Vp8DecisionList.Put(list, ref pos, reference - 2, probGolden);

        var near = FindNear(recs, mvs, mbRow, mbCol, mbCols, mbRows, signBias, SignBiasOf(reference, signBias));
        // the mode the vector is cheapest as: ZEROMV, NEARESTMV / NEARMV when it is that vector, else NEWMV
        int mv = mvs[mvb + Vp8MvRecord.Mb];
        int mode = recs[rec + Vp8MbRecord.YMode] == Vp8MbRecord.SplitMv ? Vp8MbRecord.SplitMv : InterMode(near, mv);
        int mc = Vp8FullTables.ModeContexts;
        Vp8DecisionList.Put(list, ref pos, mode == Vp8MbRecord.ZeroMv ? 0 : 1, tables[mc + near.ZeroCtx * 4 + 0]);
        if (mode == Vp8MbRecord.ZeroMv) return;
        Vp8DecisionList.Put(list, ref pos, mode == Vp8MbRecord.NearestMv ? 0 : 1, tables[mc + near.NearestCtx * 4 + 1]);
        if (mode == Vp8MbRecord.NearestMv) return;
        Vp8DecisionList.Put(list, ref pos, mode == Vp8MbRecord.NearMv ? 0 : 1, tables[mc + near.NearCtx * 4 + 2]);
        if (mode == Vp8MbRecord.NearMv) return;
        Vp8DecisionList.Put(list, ref pos, mode == Vp8MbRecord.SplitMv ? 1 : 0, tables[mc + near.SplitCtx * 4 + 3]);
        if (mode == Vp8MbRecord.SplitMv)
        {
            WriteSplit(list, ref pos, tables, recs, mvs, mbCols, mbRow, mbCol, near.Best);
            return;
        }
        Vp8MvWriter.WriteMv(list, ref pos, MvSlot, mvs[mvb + Vp8MvRecord.Mb], near.Best);
    }

    /// <summary>
    /// The near vectors and mode contexts of a macroblock from its neighbours' records and vectors as the decoder sees them (outside the
    /// frame: intra, zero vector): what ModesKernel codes with and CandidateKernel prices with, once the neighbours are final.
    /// <paramref name="signBias"/>: golden's | alt-ref's &lt;&lt; 1; <paramref name="signHere"/>: that of the macroblock's own reference.
    /// </summary>
    private static Vp8NearMvs FindNear(ArrayView<byte> recs, ArrayView<int> mvs, int mbRow, int mbCol, int mbCols, int mbRows, int signBias, int signHere)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        long mvb = ((long)mbRow * mbCols + mbCol) * Vp8MvRecord.Stride;
        int aRef = 0, aMode = 0, aMv = 0, lRef = 0, lMode = 0, lMv = 0, alRef = 0, alMode = 0, alMv = 0;
        if (mbRow > 0)
        {
            long ar = rec - (long)mbCols * Vp8MbRecord.Size;
            aRef = recs[ar + Vp8MbRecord.RefFrame];
            aMode = recs[ar + Vp8MbRecord.YMode];
            aMv = mvs[mvb - (long)mbCols * Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        if (mbCol > 0)
        {
            long lr = rec - Vp8MbRecord.Size;
            lRef = recs[lr + Vp8MbRecord.RefFrame];
            lMode = recs[lr + Vp8MbRecord.YMode];
            lMv = mvs[mvb - Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        if ((mbRow > 0) & (mbCol > 0))
        {
            long alr = rec - ((long)mbCols + 1) * Vp8MbRecord.Size;
            alRef = recs[alr + Vp8MbRecord.RefFrame];
            alMode = recs[alr + Vp8MbRecord.YMode];
            alMv = mvs[mvb - ((long)mbCols + 1) * Vp8MvRecord.Stride + Vp8MvRecord.Mb];
        }
        return Vp8NearMvs.Find(aRef, aMode, aMv, SignBiasOf(aRef, signBias), lRef, lMode, lMv, SignBiasOf(lRef, signBias),
            alRef, alMode, alMv, SignBiasOf(alRef, signBias), signHere,
            -((mbCol * 16) << 3), ((mbCols - 1 - mbCol) * 16) << 3, -((mbRow * 16) << 3), ((mbRows - 1 - mbRow) * 16) << 3);
    }

    /// <summary>The sign bias of a record's reference (0 intra, 1 LAST: 0; 2 golden, 3 alt-ref: their bits of <paramref name="signBias"/>).</summary>
    private static int SignBiasOf(int reference, int signBias) => reference < 2 ? 0 : (signBias >> (reference - 2)) & 1;

    /// <summary>The mode a macroblock's vector is coded as: ZEROMV, NEARESTMV or NEARMV where it is that vector, else NEWMV.</summary>
    private static int InterMode(Vp8NearMvs near, int mv)
        => mv == 0 ? Vp8MbRecord.ZeroMv : mv == near.Nearest ? Vp8MbRecord.NearestMv : mv == near.Near ? Vp8MbRecord.NearMv : Vp8MbRecord.NewMv;

    /// <summary>The cost in 1/256 bits of a 16x16 vector's mode (<see cref="InterMode"/>) and, for NEWMV, its difference to best_mv: WriteMacroblock's bits.</summary>
    private static int InterModeCost(ArrayView<byte> tables, ArrayView<int> cost, Vp8NearMvs near, int mv)
    {
        int mc = Vp8FullTables.ModeContexts, mode = InterMode(near, mv);
        int c = BitCost(cost, tables[mc + near.ZeroCtx * 4 + 0], mode == Vp8MbRecord.ZeroMv ? 0 : 1);
        if (mode != Vp8MbRecord.ZeroMv)
        {
            c += BitCost(cost, tables[mc + near.NearestCtx * 4 + 1], mode == Vp8MbRecord.NearestMv ? 0 : 1);
            if (mode != Vp8MbRecord.NearestMv)
            {
                c += BitCost(cost, tables[mc + near.NearCtx * 4 + 2], mode == Vp8MbRecord.NearMv ? 0 : 1);
                if (mode != Vp8MbRecord.NearMv)
                    c += BitCost(cost, tables[mc + near.SplitCtx * 4 + 3], 0) + Vp8MvWriter.MvCost(cost, tables, ModeProbsAt + MvSlot, mv, near.Best);
            }
        }
        return c;
    }

    /// <summary>
    /// Thread = one macroblock: from the full-pixel search's vector (<paramref name="fullPel"/>, <see cref="Vp8MvRecord"/>
    /// packing), the half-pixel then the quarter-pixel neighbours and zero, each scored as the sum of absolute differences between
    /// the source luma (<paramref name="src"/>, the macroblock-aligned plane) and the decoder's prediction from the reference at
    /// <paramref name="refBase"/> in <paramref name="frames"/>, plus <paramref name="lengthCost"/> per quarter pixel of the vector.
    /// The vector stays inside the frame plus 16 pixels (libvpx's mv bounds: the decoder does not clamp it). <paramref name="reference"/> 0,
    /// LAST: writes the macroblock's record (inter, LAST, skipped), its vectors and the score; 1 golden, 2 alt-ref: the vector and its
    /// score only (<see cref="ReferenceAt"/>), candidates of the inter choice (<see cref="Candidate"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RefineKernel(Index1D index, ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, ArrayView<int> fullPel,
        ArrayView<byte> recs, ArrayView<int> mvs, int refBase, int mbCols, int mbRows, int lengthCost, int reference, int taps)
    {
        int mb = index;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        int w = mbCols * 16, h = mbRows * 16;
        int lo = -((mbCol * 16) << 3) - 128, hi = (((mbCols - 1 - mbCol) * 16) << 3) + 128;
        int top = -((mbRow * 16) << 3) - 128, bottom = (((mbRows - 1 - mbRow) * 16) << 3) + 128;
        int start = fullPel[mb];
        int row = Vp8MvRecord.Row(start), col = Vp8MvRecord.Col(start);
        row = row < top ? top : row > bottom ? bottom : row;
        col = col < lo ? lo : col > hi ? hi : col;
        int bestRow = row, bestCol = col;
        int best = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, row, col, lengthCost, taps);
        int zero = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, 0, 0, 0, taps);
        if (zero <= best) { best = zero; bestRow = 0; bestCol = 0; }
        // half pixels (4 eighths), then quarter pixels (2) around the best so far
        for (int step = 4; step >= 2; step -= 2)
        {
            int cRow = bestRow, cCol = bestCol;
            for (int k = 0; k < 9; k++)
            {
                int r = cRow + (k / 3 - 1) * step, c = cCol + (k % 3 - 1) * step;
                if ((k == 4) | (r < top) | (r > bottom) | (c < lo) | (c > hi)) continue;
                int cost = Cost(frames, itab, src, refBase, w, h, mbRow, mbCol, r, c, lengthCost, taps);
                if (cost < best) { best = cost; bestRow = r; bestCol = c; }
            }
        }
        int mv = Vp8MvRecord.Pack(bestRow, bestCol);
        long refs = ReferenceAt(mbCols, mbRows, mb);
        if (reference != 0)
        {
            mvs[refs + reference * 2 - 1] = mv;
            mvs[refs + reference * 2] = best;
            return;
        }
        mvs[refs] = best;
        long rec = (long)mb * Vp8MbRecord.Size;
        for (int k = 0; k < Vp8MbRecord.Size; k++) recs[rec + k] = 0;
        recs[rec + Vp8MbRecord.YMode] = Vp8MbRecord.NewMv;
        recs[rec + Vp8MbRecord.RefFrame] = 1;
        recs[rec + Vp8MbRecord.Skip] = 1;
        long mvb = (long)mb * Vp8MvRecord.Stride;
        for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = mv;
    }

    /// <summary>The sum of absolute luma differences of a macroblock predicted with (row, col), plus the vector's length cost.</summary>
    private static int Cost(ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, int refBase, int w, int h,
        int mbRow, int mbCol, int row, int col, int lengthCost, int taps)
    {
        int ar = row < 0 ? -row : row, ac = col < 0 ? -col : col;
        return BlockSad(frames, itab, src, refBase, w, h, mbCol * 16, mbRow * 16, 16, row, col, taps) + lengthCost * ((ar + ac) >> 1);
    }

    /// <summary>The sum of absolute luma differences of the n x n block at (x0, y0) predicted with (row, col) from the frame at <paramref name="refBase"/>.</summary>
    private static int BlockSad(ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, int refBase, int w, int h, int x0, int y0, int n, int row, int col, int taps)
    {
        int sad = 0;
        for (int k = 0; k < n * n; k++)
        {
            int y = y0 + k / n, x = x0 + k % n;
            int d = src[y * w + x] - Vp8FullInterKernel.Sample(frames, itab, refBase, w, h, x, y, row, col, taps);
            sad += d < 0 ? -d : d;
        }
        return sad;
    }

    /// <summary>
    /// A macroblock's split vectors in the vectors buffer, past the frame's <see cref="Vp8MvRecord"/> records: the sub-blocks' vectors of the
    /// 8x8 search (16, equal within a quadrant), of the 4x4 search (16), then those vectors' luma differences: the sub-blocks' (16)
    /// and the quadrants' (4).
    /// </summary>
    internal const int SplitStride = 52;

    /// <summary>
    /// A macroblock's reference search results, past every split vector: LAST's score, golden's vector and score, alt-ref's vector and
    /// score (RefineKernel; a score is the luma differences plus the vector's length cost).
    /// </summary>
    internal const int ReferenceStride = 5;

    private static long ReferenceAt(int mbCols, int mbRows, int mb) => (long)mbCols * mbRows * (Vp8MvRecord.Stride + SplitStride) + (long)mb * ReferenceStride;

    /// <summary>
    /// The reference a macroblock's split vectors are searched and tried on: the one its own search found the least difference on (the results at
    /// <paramref name="refs"/>), 0 LAST, 1 golden, 2 alt-ref, the last two where they were searched for this frame.
    /// </summary>
    private static int SplitReference(ArrayView<int> mvs, long refs, bool golden, bool alt)
    {
        int reference = golden & (mvs[refs + 2] < mvs[refs]) ? 1 : 0;
        int least = reference == 0 ? mvs[refs] : mvs[refs + 2];
        return alt & (mvs[refs + 4] < least) ? 2 : reference;
    }

    private static long SplitAt(int mbCols, int mbRows, int mb) => (long)mbCols * mbRows * Vp8MvRecord.Stride + (long)mb * SplitStride;

    /// <summary>A vector inside the frame plus 16 pixels as seen from the macroblock (libvpx's bounds: the decoder does not clamp it).</summary>
    private static int ClampToFrame(int mv, int mbCols, int mbRows, int mbCol, int mbRow)
        => Vp8NearMvs.ClampMv2(mv, -((mbCol * 16) << 3), ((mbCols - 1 - mbCol) * 16) << 3, -((mbRow * 16) << 3), ((mbRows - 1 - mbRow) * 16) << 3);

    /// <summary>
    /// Thread = one 8x8 quadrant of a macroblock (<paramref name="subBlocks"/> 0: index = mb * 4 + quadrant), after RefineKernel, or, once
    /// those are done, one 4x4 sub-block (1: index = mb * 16 + sub-block): its vector, a candidate of SPLITMV, and the vector's luma
    /// differences into <paramref name="mvs"/> at <see cref="SplitAt"/>. A quadrant starts from the macroblock's vector, the eight
    /// surrounding macroblocks' (an edge of a moving object: one side moves as a neighbour does) and zero, then moves by whole
    /// pixels twice, half and quarter pixels; a sub-block starts from the quadrants' vectors, then half and quarter pixels. Scored by
    /// the sum of absolute differences on the decoder's prediction plus <paramref name="sadPerBit"/> a bit for what a vector other than
    /// the macroblock's costs (CandidateKernel settles them and PriceKernel compares them exactly). All on the macroblock's best reference
    /// (<see cref="SplitReference"/>): LAST at <paramref name="lastBase"/>, golden, alt-ref (-1: not searched).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SplitSearchKernel(Index1D index, ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, ArrayView<int> mvs,
        int lastBase, int goldenBase, int altBase, int mbCols, int mbRows, int sadPerBit, int subBlocks, int taps)
    {
        bool quad = subBlocks == 0;
        int i = index, units = quad ? 4 : 16, mb = i / units, b = i - mb * units;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        int w = mbCols * 16, h = mbRows * 16, n = quad ? 8 : 4;
        long outAt = SplitAt(mbCols, mbRows, mb);
        long refs = ReferenceAt(mbCols, mbRows, mb);
        int reference = SplitReference(mvs, refs, goldenBase >= 0, altBase >= 0), refBase = reference == 0 ? lastBase : reference == 1 ? goldenBase : altBase;
        // where a macroblock's vector on that reference is, and how far the next one's
        long vectors = reference == 0 ? Vp8MvRecord.Mb : ReferenceAt(mbCols, mbRows, 0) + reference * 2 - 1;
        int stride = reference == 0 ? Vp8MvRecord.Stride : ReferenceStride;
        int own = mvs[vectors + (long)mb * stride];
        int x0 = mbCol * 16 + (quad ? (b & 1) * 8 : (b & 3) * 4), y0 = mbRow * 16 + (quad ? (b >> 1) * 8 : (b >> 2) * 4);
        int q0 = quad ? 0 : (b >> 3) * 2 + ((b & 3) >> 1);   // a sub-block's quadrant
        int start = quad ? own : mvs[outAt + Quadrant(q0)];
        int bestMv = start, best = int.MaxValue, passes = quad ? 5 : 3;
        for (int p = 0; p < passes; p++)
        {
            int centre = bestMv;
            int step = quad ? (p <= 2 ? 8 : p == 3 ? 4 : 2) : (p == 1 ? 4 : 2);
            for (int k = 0; k < 10; k++)
            {
                int mv = start;
                bool use = true;
                if (p > 0)
                {
                    use = (k < 9) & (k != 4);
                    mv = Vp8MvRecord.Pack(Vp8MvRecord.Row(centre) + (k / 3 - 1) * step, Vp8MvRecord.Col(centre) + (k % 3 - 1) * step);
                }
                else if (quad)
                {
                    // the macroblock's own vector (k = 4), its neighbours', zero (k = 9)
                    int r = mbRow + k / 3 - 1, c = mbCol + k % 3 - 1;
                    use = (k == 9) | ((r >= 0) & (r < mbRows) & (c >= 0) & (c < mbCols));
                    mv = 0;
                    if (use & (k != 9)) mv = mvs[vectors + ((long)r * mbCols + c) * stride];
                }
                else
                {
                    use = k < 5;
                    if ((k > 0) & use) mv = mvs[outAt + Quadrant(k - 1)];
                }
                if (use)
                {
                    int inside = ClampToFrame(mv, mbCols, mbRows, mbCol, mbRow);
                    int cost = BlockSad(frames, itab, src, refBase, w, h, x0, y0, n, Vp8MvRecord.Row(inside), Vp8MvRecord.Col(inside), taps);
                    // a vector the block shares with its parent codes in a bit or two, another one in about ten
                    if (inside != start) cost += 8 * sadPerBit;
                    if (cost < best) { best = cost; bestMv = inside; }
                }
            }
        }
        int sad = best - (bestMv != start ? 8 * sadPerBit : 0);
        if (quad)
        {
            int at = Quadrant(b);
            mvs[outAt + at] = bestMv; mvs[outAt + at + 1] = bestMv; mvs[outAt + at + 4] = bestMv; mvs[outAt + at + 5] = bestMv;
            mvs[outAt + 48 + b] = sad;
        }
        else { mvs[outAt + 16 + b] = bestMv; mvs[outAt + 32 + b] = sad; }
    }

    /// <summary>The first sub-block of an 8x8 quadrant (0, 2, 8, 10).</summary>
    private static int Quadrant(int k) => (k >> 1) * 8 + (k & 1) * 2;

    /// <summary>The partition a sub-block belongs to: SPLITMV partitioning 0 16x8, 1 8x16, 2 8x8, 3 4x4 (vp8_mbsplits).</summary>
    private static int PartitionOf(int partitioning, int b)
        => partitioning == 0 ? b >> 3 : partitioning == 1 ? (b & 2) >> 1 : partitioning == 2 ? (b >> 3) * 2 + ((b & 2) >> 1) : b;

    /// <summary>How many partitions a partitioning has.</summary>
    private static int PartitionCount(int partitioning) => partitioning < 2 ? 2 : partitioning == 2 ? 4 : 16;

    /// <summary>
    /// The vectors to the left of (<paramref name="above"/> false) and above sub-block <paramref name="k"/>: this macroblock's (own[ownAt ..]), or across its edge the
    /// neighbour's (its sub-block's where it is SPLITMV, else its macroblock vector: 0 when intra or outside the frame), as the
    /// decoder's Vp8FullModeKernel takes them.
    /// </summary>
    private static int SubNeighbour(ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<int> own, long ownAt, int mbCols, int mbRow, int mbCol, int k, bool above)
    {
        long mb = (long)mbRow * mbCols + mbCol;
        bool inside = above ? (k >> 2) != 0 : (k & 3) != 0;
        if (inside) return own[ownAt + k - (above ? 4 : 1)];
        bool exists = above ? mbRow > 0 : mbCol > 0;
        int mv = 0;
        if (exists)
        {
            long nb = mb - (above ? mbCols : 1), nbMvs = nb * Vp8MvRecord.Stride;
            bool split = recs[nb * Vp8MbRecord.Size + Vp8MbRecord.YMode] == Vp8MbRecord.SplitMv;
            mv = mvs[nbMvs + (split ? k + (above ? 12 : 3) : Vp8MvRecord.Mb)];
        }
        return mv;
    }

    /// <summary>Where a partition's sub_mv_ref probabilities are (vp8_mv_cont by which of the left and above vectors are zero or equal).</summary>
    private static int SubMvProbs(int left, int above)
        => Vp8FullTables.SubMvRef + (((above == 0 ? 1 : 0) << 2) | ((left == 0 ? 1 : 0) << 1) | (left == above ? 1 : 0)) * 3;

    /// <summary>The cost in 1/256 bits of a partition's vector: LEFT4X4, ABOVE4X4, ZERO4X4 or NEW4X4 with its difference to best_mv (WriteSplit's bits).</summary>
    private static int SubMvCost(ArrayView<byte> tables, ArrayView<int> cost, int mv, int left, int above, int best)
    {
        int pb = SubMvProbs(left, above);
        int c = BitCost(cost, tables[pb + 0], mv == left ? 0 : 1);
        if (mv != left)
        {
            c += BitCost(cost, tables[pb + 1], mv == above ? 0 : 1);
            if (mv != above)
            {
                c += BitCost(cost, tables[pb + 2], mv == 0 ? 0 : 1);
                if (mv != 0) c += Vp8MvWriter.MvCost(cost, tables, ModeProbsAt + MvSlot, mv, best);
            }
        }
        return c;
    }

    /// <summary>The cost in 1/256 bits of SPLITMV and its partitioning (split_mv_tree: 110, 111, 150).</summary>
    private static int SplitModeCost(ArrayView<byte> tables, ArrayView<int> cost, Vp8NearMvs near, int partitioning)
    {
        int mc = Vp8FullTables.ModeContexts;
        int c = BitCost(cost, tables[mc + near.ZeroCtx * 4 + 0], 1) + BitCost(cost, tables[mc + near.NearestCtx * 4 + 1], 1)
            + BitCost(cost, tables[mc + near.NearCtx * 4 + 2], 1) + BitCost(cost, tables[mc + near.SplitCtx * 4 + 3], 1);
        c += BitCost(cost, 110, partitioning == 3 ? 0 : 1);
        if (partitioning != 3) c += BitCost(cost, 111, partitioning == 2 ? 0 : 1);
        if (partitioning < 2) c += BitCost(cost, 150, partitioning);
        return c;
    }

    /// <summary>The partitioning that expresses four quadrant vectors with the fewest partitions: 0 16x8, 1 8x16, 2 8x8; -1 when they are all equal.</summary>
    private static int QuadrantPartitioning(ArrayView<int> mvs, long at)
    {
        int a = mvs[at + 0], b = mvs[at + 2], c = mvs[at + 8], d = mvs[at + 10];
        bool rows = (a == b) & (c == d), cols = (a == c) & (b == d);
        return rows & cols ? -1 : rows ? 0 : cols ? 1 : 2;
    }

    /// <summary>The luma differences of partition <paramref name="j"/> with its searched vector, as SplitSearchKernel measured them (the splits record at <paramref name="splits"/>).</summary>
    private static int SearchedSad(ArrayView<int> mvs, long splits, int partitioning, int j)
    {
        if (partitioning == 3) return mvs[splits + 32 + j];
        int sad = 0;
        for (int u = 0; u < 4; u++) sad += PartitionOf(partitioning, Quadrant(u)) == j ? mvs[splits + 48 + u] : 0;
        return sad;
    }

    /// <summary>
    /// A split candidate's vectors settled partition by partition in coding order into cands[<paramref name="ownAt"/> + 0 .. 15]: each takes
    /// the searched vector (the splits record at <paramref name="splits"/>), the left one, the above one or zero, by its luma differences
    /// plus q[SadPerBit] a bit of its exact cost. Returns the vectors' bits in 1/256. One partition needs the one before it, so this
    /// stays one thread's work: a vector's differences are measured only if no earlier choice had them.
    /// </summary>
    private static int SettleSplit(ArrayView<byte> frames, ArrayView<int> itab, ArrayView<byte> src, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<int> cands,
        long ownAt, ArrayView<byte> tables, ArrayView<int> cost, int refBase, int mbCols, int mbRows, int mbRow, int mbCol, int partitioning, long splits,
        int bestMv, int sadPerBit, int taps)
    {
        int w = mbCols * 16, h = mbRows * 16, bits = 0, parts = PartitionCount(partitioning);
        long from = splits + (partitioning == 3 ? 16 : 0);
        for (int j = 0; j < parts; j++)
        {
            int first = tables[Vp8FullTables.SplitFirst + partitioning * 16 + j];
            int left = SubNeighbour(recs, mvs, cands, ownAt, mbCols, mbRow, mbCol, first, false);
            int above = SubNeighbour(recs, mvs, cands, ownAt, mbCols, mbRow, mbCol, first, true);
            int searched = mvs[from + first], pick = searched, pickBits = 0;
            long least = long.MaxValue;
            for (int o = 0; o < 4; o++)
            {
                int mv = o == 0 ? searched : o == 1 ? left : o == 2 ? above : 0;
                bool seen = ((o >= 1) & (mv == searched)) | ((o >= 2) & (mv == left)) | ((o == 3) & (mv == above));
                // a neighbour's vector can point past this macroblock's bounds: the decoder would clamp it
                bool use = (ClampToFrame(mv, mbCols, mbRows, mbCol, mbRow) == mv) & !seen;
                if (use)
                {
                    int b256 = SubMvCost(tables, cost, mv, left, above, bestMv);
                    long sad = 0;
                    if (o == 0) sad = SearchedSad(mvs, splits, partitioning, j);
                    else
                        for (int b = 0; b < 16; b++)
                            if (PartitionOf(partitioning, b) == j)
                                sad += BlockSad(frames, itab, src, refBase, w, h, mbCol * 16 + (b & 3) * 4, mbRow * 16 + (b >> 2) * 4, 4, Vp8MvRecord.Row(mv), Vp8MvRecord.Col(mv), taps);
                    long c = sad * 256 + (long)sadPerBit * b256;
                    if (c < least) { least = c; pick = mv; pickBits = b256; }
                }
            }
            for (int b = 0; b < 16; b++) if (PartitionOf(partitioning, b) == j) cands[ownAt + b] = pick;
            bits += pickBits;
        }
        return bits;
    }

    /// <summary>
    /// SPLITMV after its mode bits (libvpx write_split / decode_split_mv): the partitioning, then each partition's vector as LEFT4X4,
    /// ABOVE4X4, ZERO4X4 or NEW4X4 relative to <paramref name="best"/> (best_mv).
    /// </summary>
    private static void WriteSplit(ArrayView<short> list, ref long pos, ArrayView<byte> tables, ArrayView<byte> recs, ArrayView<int> mvs,
        int mbCols, int mbRow, int mbCol, int best)
    {
        long mb = (long)mbRow * mbCols + mbCol, mvb = mb * Vp8MvRecord.Stride;
        int sp = recs[mb * Vp8MbRecord.Size + Vp8MbRecord.Partitioning];
        Vp8DecisionList.Put(list, ref pos, sp == 3 ? 0 : 1, 110);
        if (sp != 3) Vp8DecisionList.Put(list, ref pos, sp == 2 ? 0 : 1, 111);
        if (sp < 2) Vp8DecisionList.Put(list, ref pos, sp, 150);
        int parts = PartitionCount(sp);
        for (int j = 0; j < parts; j++)
        {
            int k = tables[Vp8FullTables.SplitFirst + sp * 16 + j];
            int left = SubNeighbour(recs, mvs, mvs, mvb, mbCols, mbRow, mbCol, k, false), above = SubNeighbour(recs, mvs, mvs, mvb, mbCols, mbRow, mbCol, k, true);
            int mv = mvs[mvb + k], pb = SubMvProbs(left, above);
            Vp8DecisionList.Put(list, ref pos, mv == left ? 0 : 1, tables[pb + 0]);
            if (mv != left)
            {
                Vp8DecisionList.Put(list, ref pos, mv == above ? 0 : 1, tables[pb + 1]);
                if (mv != above)
                {
                    Vp8DecisionList.Put(list, ref pos, mv == 0 ? 0 : 1, tables[pb + 2]);
                    if (mv != 0) Vp8MvWriter.WriteMv(list, ref pos, MvSlot, mv, best);
                }
            }
        }
    }

    /// <summary>
    /// A sub-block mode on vp8_bmode_tree (0 DC, 1 TM, 2 VE, 3 HE, 4 LD, 5 RD, 6 VR, 7 VL, 8 HD, 9 HU) with the probabilities at
    /// tables[pb ..]: the inverse of the decoder's Vp8FullModeKernel.ReadBMode.
    /// </summary>
    private static void WriteBMode(ArrayView<short> list, ref long pos, ArrayView<byte> tables, int pb, int mode)
    {
        Vp8DecisionList.Put(list, ref pos, mode == 0 ? 0 : 1, tables[pb + 0]);
        if (mode == 0) return;
        Vp8DecisionList.Put(list, ref pos, mode == 1 ? 0 : 1, tables[pb + 1]);
        if (mode == 1) return;
        Vp8DecisionList.Put(list, ref pos, mode == 2 ? 0 : 1, tables[pb + 2]);
        if (mode == 2) return;
        bool right = (mode == 4) | (mode >= 7);   // LD, VL, HD, HU
        Vp8DecisionList.Put(list, ref pos, right ? 1 : 0, tables[pb + 3]);
        if (!right)
        {
            Vp8DecisionList.Put(list, ref pos, mode == 3 ? 0 : 1, tables[pb + 4]);
            if (mode != 3) Vp8DecisionList.Put(list, ref pos, mode - 5, tables[pb + 5]);   // RD 0, VR 1
            return;
        }
        Vp8DecisionList.Put(list, ref pos, mode == 4 ? 0 : 1, tables[pb + 6]);
        if (mode == 4) return;
        Vp8DecisionList.Put(list, ref pos, mode == 7 ? 0 : 1, tables[pb + 7]);
        if (mode != 7) Vp8DecisionList.Put(list, ref pos, mode - 8, tables[pb + 8]);   // HD 0, HU 1
    }

    /// <summary>One coded (not skipped) macroblock's tokens, on the frame's probabilities (<see cref="ProbsAt"/>).</summary>
    private static void WriteTokens(ref Vp8BoolEncoderGpuState tw, ArrayView<byte> p, ArrayView<byte> tables, ArrayView<byte> recs,
        ArrayView<short> coeffs, ArrayView<byte> blockConsts, int mbCols, int mbRow, int mbCol)
    {
        long mb = (long)mbRow * mbCols + mbCol, cBase = mb * Vp8FullTokenKernel.CoeffsPerMb;
        // B_PRED (and SPLITMV) macroblocks have no Y2 block: their luma blocks carry their own DC (type 3 from position 0)
        bool hasY2 = HasY2(recs[mb * Vp8MbRecord.Size + Vp8MbRecord.YMode]);
        int ctx = NeighbourContexts(coeffs, recs, mbCols, mbRow, mbCol);
        // block b: 0 = Y2 (type 1), 1 .. 16 luma (type 0 from position 1 after a Y2 block, else type 3 from 0), 17 .. 24 U then V (type 2)
        for (int b = hasY2 ? 0 : 1; b < 25; b++)
        {
            int type, first, ai, li;
            long at;
            if (b == 0) { type = 1; first = 0; ai = 8; li = 8; at = cBase + 24 * 16; }
            else if (b < 17) { int k = b - 1; type = hasY2 ? 0 : 3; first = hasY2 ? 1 : 0; ai = k & 3; li = k >> 2; at = cBase + k * 16; }
            else
            {
                int j = b - 17, plane = j >> 2, jj = j & 3;
                type = 2; first = 0; ai = 4 + plane * 2 + (jj & 1); li = 4 + plane * 2 + (jj >> 1); at = cBase + (16 + j) * 16;
            }
            int eob = Vp8CoefBlockEncoderGpu.Encode(ref tw, p, tables.SubView(ProbsAt + type * 264, 264), blockConsts,
                ((ctx >> ai) & 1) + ((ctx >> (LeftCtx + li)) & 1), first, coeffs.SubView(at, 16));
            ctx = SetContext(ctx, ai, li, eob > 0 ? 1 : 0);
        }
    }

    /// <summary>
    /// Thread = one macroblock: the residual of the source (<paramref name="src"/>, a Vp8FrameLayout frame) to the prediction in
    /// <paramref name="frames"/> at <paramref name="curBase"/>, coded by <see cref="CodeLuma"/> / <see cref="CodeChroma"/> into
    /// coeffs[mb * 400 ..] as the decoder's token kernel stores them (Y2 = block 24); the record's HasCoef / Skip; its distortion
    /// into <paramref name="costs"/>[mb] (PriceKernel adds its bits, which depend on the neighbours' final choices, and compares it
    /// with the other vectors'). <paramref name="q"/>: the quantizers of the record's segment (<see cref="QArg"/>).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ResidualKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<long> costs, ArrayView<int> q, int curBase, int mbCols, int mbRows)
    {
        int mb = index;
        int mbRow = mb / mbCols, mbCol = mb - mbRow * mbCols;
        long cBase = (long)mb * Vp8FullTokenKernel.CoeffsPerMb;
        int any = 0, seg = recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.Segment];
        long d = CodeLuma(frames, src, coeffs, cBase, curBase, mbCols, mbRow, mbCol, -1, 0, true, q, seg, ref any)
            + CodeChroma(frames, src, coeffs, cBase, curBase, mbCols, mbRows, mbRow, mbCol, -1, q, seg, ref any);
        long rec = (long)mb * Vp8MbRecord.Size;
        recs[rec + Vp8MbRecord.HasCoef] = (byte)(any != 0 ? 1 : 0);
        recs[rec + Vp8MbRecord.Skip] = (byte)(any != 0 ? 0 : 1);
        costs[mb] = d;
    }

    /// <summary>The <c>q</c> buffer of the residual, inter choice and intra kernels: each segment's quantizer factors and lambda, the frames' places.</summary>
    internal static class QArg
    {
        // one value for each of the four segments: [name + segment]
        public const int Y1Ac = 0, Y1Dc = 4, Y2Dc = 8, Y2Ac = 12, UvDc = 16, UvAc = 20, Lambda = 24, SadPerBit = 28;
        // one value for the frame
        public const int BPred = 32, KeyFrame = 33, CurBase = 34, RefBase = 35, Split = 36, GoldenBase = 37, AltBase = 38;
        // the stream version's prediction: where its filter's taps start in the int tables, what chroma vectors are masked with (~7: full pixels)
        public const int Taps = 39, FullMask = 40;
        // golden's sign bias | alt-ref's << 1
        public const int SignBias = 41, Count = 42;
    }

    /// <summary>
    /// The inter choice's candidates, <see cref="Stride"/> ints each, <see cref="Count"/> for each macroblock of a diagonal (its slot: the row
    /// less the diagonal's first). 0: the searched vector (coded already: ResidualKernel); 1 .. 3: NEARESTMV's, NEARMV's and the zero vector,
    /// the first of equal ones only; 4: SPLITMV with the 8x8 search's vectors as 16x8, 8x16 or 8x8 partitions; 5: with the 4x4 search's, both on
    /// the reference the macroblock's search liked best.
    /// Then golden (6 .. 8) and alt-ref (9 .. 11), where they are other pictures than LAST and their search found less difference than
    /// LAST's: the searched vector, the nearest one, zero.
    /// </summary>
    internal static class Candidate
    {
        public const int Count = 12;
        // whether it is tried; its Vp8MbRecord mode and partitioning; its mode's, vectors' and reference's bits in 1/256
        public const int Use = 0, Mode = 1, Partitioning = 2, Rate = 3;
        // its vectors as a Vp8MvRecord (17); for each of its 24 4x4 blocks the quantizer's squared error, then DC * 2 + 1 if a level is not 0
        public const int Vectors = 4, Blocks = 21;
        // whether any level is not 0; the token contexts of the macroblock (in candidate 0's record only); the reference: 0 LAST, 1 golden, 2 alt-ref
        public const int Coded = 69, Contexts = 70, Ref = 71, Stride = 72;

        public static long At(int slot, int k) => ((long)slot * Count + k) * Stride;

        /// <summary>The reference: 0 LAST, 1 golden, 2 alt-ref; the split candidates' (4, 5) is the macroblock's (<see cref="SplitReference"/>).</summary>
        public static int Reference(int k) => k < 6 ? 0 : k < 9 ? 1 : 2;

        /// <summary>Where a candidate's levels are: past the frame's and the intra trials' (<see cref="IntraScratch"/> for each row and one).</summary>
        public static long Levels(int mbCols, int mbRows, int slot, int k)
            => ((long)mbCols * mbRows + (long)slot * Count + k) * Vp8FullTokenKernel.CoeffsPerMb + (mbRows + 1L) * IntraScratch;

        /// <summary>Where a candidate's D + lambda R is in the costs buffer: past the macroblocks'.</summary>
        public static long Price(int mbCols, int mbRows, int slot, int k) => (long)mbCols * mbRows + (long)slot * Count + k;
    }

    /// <summary>
    /// The inter choice of the wavefront diagonal <paramref name="diag"/> (rows from <paramref name="rowLo"/>), first of four launches (then
    /// CodeCandidateKernel, PriceKernel, CommitKernel): the <see cref="Candidate"/>s and what their modes and vectors cost. The
    /// neighbours above and to the left are final, so the near vectors, the mode and vector bits and the tokens' contexts are the
    /// bitstream's own. Thread = slot * 3 + 0: every candidate of the macroblock but the SPLITMV ones, + 1 and + 2: those
    /// (<see cref="SettleSplit"/>; q[Split]).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CandidateKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<int> mvs, ArrayView<int> cands, ArrayView<int> q, ArrayView<byte> tables, ArrayView<int> cost, ArrayView<int> itab,
        int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, slot = i / 3, part = i - slot * 3;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
        int mb = mbRow * mbCols + mbCol;
        long splits = SplitAt(mbCols, mbRows, mb);
        int signBias = q[QArg.SignBias];
        var near = FindNear(recs, mvs, mbRow, mbCol, mbCols, mbRows, signBias, 0);   // for LAST, whose sign bias is 0
        if (part == 0)
        {
            // toward a reference of sign bias 1 the vectors of neighbours on the others turn round
            var turned = near;
            if (signBias != 0) turned = FindNear(recs, mvs, mbRow, mbCol, mbCols, mbRows, signBias, 1);
            cands[Candidate.At(slot, 0) + Candidate.Contexts] = NeighbourContexts(coeffs, recs, mbCols, mbRow, mbCol);
            int near2 = near.Near, searched = mvs[(long)mb * Vp8MvRecord.Stride + Vp8MvRecord.Mb];
            long refs = ReferenceAt(mbCols, mbRows, mb);
            int lastScore = mvs[refs];
            for (int k = 0; k < Candidate.Count; k++)
            {
                int reference = Candidate.Reference(k), kind = k < 6 ? k : (k - 6) % 3;
                var own = SignBiasOf(reference + 1, signBias) != 0 ? turned : near;
                int nearest = own.Nearest;
                int mv = k == 0 ? searched : k == 1 ? nearest : k == 2 ? near2 : 0;
                bool seen = ((k >= 1) & (mv == searched)) | ((k >= 2) & (mv == nearest)) | ((k == 3) & (mv == near2));
                bool use = !seen;
                if (reference != 0)
                {
                    int found = mvs[refs + reference * 2 - 1];
                    mv = kind == 0 ? found : kind == 1 ? nearest : 0;
                    seen = ((kind >= 1) & (mv == found)) | ((kind == 2) & (mv == nearest));
                    use = (q[QArg.GoldenBase + reference - 1] >= 0) & (mvs[refs + reference * 2] < lastScore) & !seen;
                }
                if ((k != 4) & (k != 5))
                {
                    long at = Candidate.At(slot, k);
                    cands[at + Candidate.Use] = use ? 1 : 0;
                    if (use)
                    {
                        cands[at + Candidate.Mode] = InterMode(own, mv);
                        cands[at + Candidate.Partitioning] = 0;
                        cands[at + Candidate.Ref] = reference;
                        cands[at + Candidate.Rate] = InterModeCost(tables, cost, own, mv) + ReferenceCost(cost, reference);
                        for (int v = 0; v < Vp8MvRecord.Stride; v++) cands[at + Candidate.Vectors + v] = mv;
                    }
                }
            }
        }
        else
        {
            long at = Candidate.At(slot, 3 + part), own = at + Candidate.Vectors;
            int partitioning = part == 1 ? QuadrantPartitioning(mvs, splits) : 3;
            bool use = (q[QArg.Split] != 0) & (partitioning >= 0);
            cands[at + Candidate.Use] = use ? 1 : 0;
            if (use)
            {
                int seg = recs[(long)mb * Vp8MbRecord.Size + Vp8MbRecord.Segment];
                int reference = SplitReference(mvs, ReferenceAt(mbCols, mbRows, mb), q[QArg.GoldenBase] >= 0, q[QArg.AltBase] >= 0);
                if (SignBiasOf(reference + 1, signBias) != 0) near = FindNear(recs, mvs, mbRow, mbCol, mbCols, mbRows, signBias, 1);
                cands[at + Candidate.Mode] = Vp8MbRecord.SplitMv;
                cands[at + Candidate.Partitioning] = partitioning;
                cands[at + Candidate.Ref] = reference;
                cands[at + Candidate.Rate] = SplitModeCost(tables, cost, near, partitioning) + ReferenceCost(cost, reference)
                    + SettleSplit(frames, itab, src, recs, mvs, cands, own, tables, cost, reference == 0 ? q[QArg.RefBase] : q[QArg.GoldenBase + reference - 1], mbCols, mbRows, mbRow, mbCol, partitioning, splits,
                        near.Best, q[QArg.SadPerBit + seg], q[QArg.Taps]);
                cands[own + Vp8MvRecord.Mb] = cands[own + 15];   // the last sub-block's vector stands for the macroblock
            }
        }
    }

    /// <summary>A 4x4 block of a macroblock (0 .. 15 luma, 16 .. 19 U, 20 .. 23 V): its plane, its corner there, the plane's place in a Vp8FrameLayout frame and its stride.</summary>
    private static void BlockPlace(int block, int mbCols, int mbRows, int mbRow, int mbCol, out int plane, out int x0, out int y0, out int planeAt, out int stride)
    {
        plane = block < 16 ? 0 : block < 20 ? 1 : 2;
        int k = block & 3;
        x0 = plane == 0 ? mbCol * 16 + k * 4 : mbCol * 8 + (k & 1) * 4;
        y0 = plane == 0 ? mbRow * 16 + (block >> 2) * 4 : mbRow * 8 + (k >> 1) * 4;
        planeAt = plane == 0 ? 0 : (int)(plane == 1 ? Vp8FrameLayout.UOffset(mbCols, mbRows) : Vp8FrameLayout.VOffset(mbCols, mbRows));
        stride = plane == 0 ? mbCols * 16 : mbCols * 8;
    }

    /// <summary>
    /// The inter choice, second launch: thread = (slot * <see cref="Candidate.Count"/> + candidate) * 24 + 4x4 block: the block predicted by the
    /// decoder's rule (Vp8FullInterKernel.PredictPixel; the encoder's vectors stay inside the clamp bounds), its
    /// residual transformed and quantized into the candidate's levels as <see cref="CodeLuma"/> / <see cref="CodeChroma"/> do, a luma
    /// block's DC left to PriceKernel's Walsh transform (SPLITMV: quantized here). Candidate 0 is coded already.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CodeCandidateKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<int> cands, ArrayView<int> q, ArrayView<int> itab, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, c = i / 24, block = i - c * 24, slot = c / Candidate.Count, k = c - slot * Candidate.Count;
        long cand = Candidate.At(slot, k);
        if ((k != 0) & (cands[cand + Candidate.Use] != 0))
        {
            int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
            int seg = recs[((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size + Vp8MbRecord.Segment];
            int mode = cands[cand + Candidate.Mode], reference = cands[cand + Candidate.Ref];
            int refBase = reference == 0 ? q[QArg.RefBase] : q[QArg.GoldenBase + reference - 1], fullMask = q[QArg.FullMask], taps = q[QArg.Taps];
            long at = Candidate.Levels(mbCols, mbRows, slot, k) + block * 16;
            BlockPlace(block, mbCols, mbRows, mbRow, mbCol, out int plane, out int x0, out int y0, out int planeAt, out int stride);
            for (int p = 0; p < 16; p++)
            {
                int x = x0 + (p & 3), y = y0 + (p >> 2);
                coeffs[at + p] = (short)(src[planeAt + y * stride + x]
                    - Vp8FullInterKernel.PredictPixel(frames, itab, cands, cand + Candidate.Vectors, mode, false, refBase, mbCols, mbRows, mbCol, mbRow, plane, x, y, fullMask, taps));
            }
            for (int r = 0; r < 4; r++)
            {
                long o = at + r * 4;
                Vp8FrameSequentialEncodeKernel.FdctRow(coeffs[o], coeffs[o + 1], coeffs[o + 2], coeffs[o + 3], out short t0, out short t1, out short t2, out short t3);
                coeffs[o] = t0; coeffs[o + 1] = t1; coeffs[o + 2] = t2; coeffs[o + 3] = t3;
            }
            DctColumns(coeffs, at);
            QuantizeBlock(coeffs, at, plane, (plane == 0) & HasY2(mode), q, seg, cands, cand + Candidate.Blocks + block * 2);
        }
    }

    /// <summary>
    /// A transformed block's coefficients at coeffs[<paramref name="at"/> ..] quantized in place, its squared error into cands[<paramref name="result"/>],
    /// DC * 2 + 1 if a level is not 0 after it. <paramref name="walsh"/>: the DC belongs to the Y2 block (left 0 here, not in the error).
    /// </summary>
    private static void QuantizeBlock(ArrayView<short> coeffs, long at, int plane, bool walsh, ArrayView<int> q, int seg, ArrayView<int> cands, long result)
    {
        int any = 0, dc = coeffs[at];
        long d = 0;
        if (walsh) coeffs[at] = 0;
        else d = Quantize(coeffs, at, q[(plane == 0 ? QArg.Y1Dc : QArg.UvDc) + seg], ref any);
        int ac = q[(plane == 0 ? QArg.Y1Ac : QArg.UvAc) + seg];
        for (int n = 1; n < 16; n++) d += Quantize(coeffs, at + n, ac, ref any);
        cands[result] = (int)d;   // 16 errors of at most half a step (157 at most): far inside an int
        cands[result + 1] = dc * 2 + any;
    }

    /// <summary>
    /// The inter choice, third launch: thread = slot * <see cref="Candidate.Count"/> + candidate: its Y2 block, its distortion, its tokens'
    /// price with the contexts the bitstream will give them (<see cref="TokenRate"/>), its D + lambda R into <paramref name="costs"/>
    /// at <see cref="Candidate.Price"/> (one not tried: "infinite").
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PriceKernel(Index1D index, ArrayView<short> coeffs, ArrayView<byte> recs, ArrayView<long> costs, ArrayView<int> cands, ArrayView<int> q,
        ArrayView<byte> tables, ArrayView<int> cost, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, slot = i / Candidate.Count, k = i - slot * Candidate.Count;
        long cand = Candidate.At(slot, k), j = long.MaxValue;
        if (cands[cand + Candidate.Use] != 0)
        {
            int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
            int mb = mbRow * mbCols + mbCol;
            long rec = (long)mb * Vp8MbRecord.Size;
            int seg = recs[rec + Vp8MbRecord.Segment];
            bool hasY2 = HasY2(cands[cand + Candidate.Mode]);
            long levels = k == 0 ? (long)mb * Vp8FullTokenKernel.CoeffsPerMb : Candidate.Levels(mbCols, mbRows, slot, k);
            long d = 0;
            int any = 0;
            if (k == 0) { d = costs[mb]; any = recs[rec + Vp8MbRecord.HasCoef]; }
            else
            {
                long y2 = levels + 24 * 16;
                for (int b = 0; b < 24; b++)
                {
                    d += cands[cand + Candidate.Blocks + b * 2];
                    int dcAny = cands[cand + Candidate.Blocks + b * 2 + 1];
                    any |= dcAny & 1;
                    if (b < 16) coeffs[y2 + b] = hasY2 ? (short)(dcAny >> 1) : (short)0;
                }
                if (hasY2) d += CodeY2(coeffs, y2, q, seg, ref any);
            }
            cands[cand + Candidate.Coded] = any;
            long tokens = any != 0 ? TokenRate(tables, cost, coeffs, levels, hasY2, cands[Candidate.At(slot, 0) + Candidate.Contexts], hasY2 ? 0 : 1, 25) : 0;
            j = d + ((q[QArg.Lambda + seg] * (cands[cand + Candidate.Rate] + tokens)) >> 8);
        }
        costs[Candidate.Price(mbCols, mbRows, slot, k)] = j;
    }

    /// <summary>
    /// The inter choice, last launch: thread = slot * 25 + block (24: Y2): the candidate of least D + lambda R, the first of equal ones, is what
    /// the macroblock is coded with: its levels, its prediction into the frame at q[CurBase], and (the Y2 thread) its record, vectors
    /// and price (costs[mb], for IntraCommitKernel). The decoder's recon pass (interPass 2) adds the residual once the intra decision is made.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void CommitKernel(Index1D index, ArrayView<byte> frames, ArrayView<short> coeffs, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<long> costs,
        ArrayView<int> cands, ArrayView<int> q, ArrayView<int> itab, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, slot = i / 25, block = i - slot * 25;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
        int mb = mbRow * mbCols + mbCol, best = 0;
        long prices = Candidate.Price(mbCols, mbRows, slot, 0), least = costs[prices];
        for (int k = 1; k < Candidate.Count; k++)
        {
            long j = costs[prices + k];
            if (j < least) { least = j; best = k; }
        }
        long cand = Candidate.At(slot, best);
        int mode = cands[cand + Candidate.Mode], reference = cands[cand + Candidate.Ref];
        if (best != 0)
        {
            long from = Candidate.Levels(mbCols, mbRows, slot, best) + block * 16, to = (long)mb * Vp8FullTokenKernel.CoeffsPerMb + block * 16;
            for (int c = 0; c < 16; c++) coeffs[to + c] = coeffs[from + c];
            if (block < 24)
            {
                int refBase = reference == 0 ? q[QArg.RefBase] : q[QArg.GoldenBase + reference - 1], curBase = q[QArg.CurBase];
                int fullMask = q[QArg.FullMask], taps = q[QArg.Taps];
                BlockPlace(block, mbCols, mbRows, mbRow, mbCol, out int plane, out int x0, out int y0, out int planeAt, out int stride);
                for (int p = 0; p < 16; p++)
                {
                    int x = x0 + (p & 3), y = y0 + (p >> 2);
                    frames[curBase + planeAt + y * stride + x] =
                        (byte)Vp8FullInterKernel.PredictPixel(frames, itab, cands, cand + Candidate.Vectors, mode, false, refBase, mbCols, mbRows, mbCol, mbRow, plane, x, y, fullMask, taps);
                }
            }
        }
        if (block == 24)
        {
            long rec = (long)mb * Vp8MbRecord.Size, mvb = (long)mb * Vp8MvRecord.Stride;
            for (int v = 0; v < Vp8MvRecord.Stride; v++) mvs[mvb + v] = cands[cand + Candidate.Vectors + v];
            int coded = cands[cand + Candidate.Coded];
            recs[rec + Vp8MbRecord.YMode] = (byte)mode;
            recs[rec + Vp8MbRecord.Partitioning] = (byte)cands[cand + Candidate.Partitioning];
            recs[rec + Vp8MbRecord.RefFrame] = (byte)(reference + 1);
            recs[rec + Vp8MbRecord.HasCoef] = (byte)(coded != 0 ? 1 : 0);
            recs[rec + Vp8MbRecord.Skip] = (byte)(coded != 0 ? 0 : 1);
            costs[mb] = least;
        }
    }

    /// <summary>
    /// What the reference costs in 1/256 bits (0 LAST, 1 golden, 2 alt-ref). The frame's own prob_last / prob_gf are counted after every
    /// decision; the decisions take 200 and 128.
    /// </summary>
    private static int ReferenceCost(ArrayView<int> cost, int reference)
        => reference == 0 ? BitCost(cost, 200, 0) : BitCost(cost, 200, 1) + BitCost(cost, 128, reference - 1);

    /// <summary>
    /// The intra choice's scratch for each macroblock of a diagonal (its slot): <see cref="Shorts"/> in the coefficient buffer past the frame's levels,
    /// <see cref="Ints"/> in the candidates' buffer and <see cref="Longs"/> in the costs' buffer past the inter candidates'. A mode m (DC, V, H, TM) is
    /// the 16x16 luma mode and the chroma mode of that number at once: their levels lie in one macroblock's 25 blocks, their choices are apart.
    /// </summary>
    internal static class IntraTrial
    {
        public const int Modes = 4;
        /// <summary>B_PRED's tries in a step: two sub-blocks, ten modes each.</summary>
        public const int Tries = 20;
        // shorts: each mode's levels, B_PRED's chosen ones, the luma its trial writes over, its tries' levels
        public const int BLevels = Modes * Vp8FullTokenKernel.CoeffsPerMb, Saved = BLevels + 256, TryLevels = Saved + 256, Shorts = TryLevels + Tries * 16;
        // ints: each mode's 24 blocks (error, DC * 2 + 1 if a level is not 0); if a level is not 0 for each luma, then each chroma mode; the same for B_PRED,
        // for its sub-blocks and for its tries; its sub-blocks' modes
        public const int Blocks = 0, Any = Modes * 48, BAny = Any + 2 * Modes, BNonZero = BAny + 1, TryNonZero = BNonZero + 16, BMode = TryNonZero + Tries,
            Ints = BMode + 16;
        // longs: D + lambda R of each luma, then each chroma mode, the tokens' part of each; B_PRED's two, its sub-blocks' and its tries'
        public const int Price = 0, Tokens = 2 * Modes, BPrice = 4 * Modes, BTokens = BPrice + 1, SubPrice = BTokens + 1, SubTokens = SubPrice + 16,
            TryPrice = SubTokens + 16, TryTokens = TryPrice + Tries, Longs = TryTokens + Tries;

        public static long ShortsAt(int mbCols, int mbRows, int slot) => (long)mbCols * mbRows * Vp8FullTokenKernel.CoeffsPerMb + (long)slot * Shorts;
        public static long LevelsAt(int mbCols, int mbRows, int slot, int mode) => ShortsAt(mbCols, mbRows, slot) + mode * Vp8FullTokenKernel.CoeffsPerMb;
        public static long IntsAt(int mbRows, int slot) => (long)mbRows * Candidate.Count * Candidate.Stride + (long)slot * Ints;
        public static long LongsAt(int mbCols, int mbRows, int slot) => Candidate.Price(mbCols, mbRows, mbRows, 0) + (long)slot * Longs;
    }

    /// <summary>Shorts of a macroblock's intra scratch past the frame's levels in the coefficient buffer.</summary>
    internal const int IntraScratch = IntraTrial.Shorts;

    /// <summary>
    /// The intra choice of the wavefront diagonal <paramref name="diag"/> (rows from <paramref name="rowLo"/>), first of four launches (then
    /// BPredKernel, IntraPriceKernel, IntraCommitKernel), after the macroblocks of earlier diagonals are reconstructed. Thread = (slot * 4 + mode) * 24 +
    /// 4x4 block: the block predicted in a 16x16 luma or 8x8 chroma mode from the reconstructed neighbours by the decoder's rules (<see cref="Pred"/>),
    /// its residual transformed and quantized into the mode's levels, a luma block's DC left to IntraPriceKernel's Walsh transform.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraBlockKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs,
        ArrayView<int> cands, ArrayView<int> q, int curBase, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, c = i / 24, block = i - c * 24, slot = c / IntraTrial.Modes, mode = c - slot * IntraTrial.Modes;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
        int seg = recs[((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size + Vp8MbRecord.Segment];
        BlockPlace(block, mbCols, mbRows, mbRow, mbCol, out int plane, out int x0, out int y0, out int planeAt, out int stride);
        int n = plane == 0 ? 16 : 8;
        long at = IntraTrial.LevelsAt(mbCols, mbRows, slot, mode) + block * 16;
        int dc = mode == 0 ? Dc(frames, curBase + planeAt, stride, mbRow, mbCol, n) : 0;
        Forward(frames, src, coeffs, at, curBase + planeAt, planeAt, stride, x0, y0, mode, dc, mbRow, mbCol, n);
        QuantizeBlock(coeffs, at, plane, plane == 0, q, seg, cands, IntraTrial.IntsAt(mbRows, slot) + IntraTrial.Blocks + (mode * 24 + block) * 2);
    }

    /// <summary>
    /// The intra choice, second launch (where q[BPred]; explicitly grouped, any number of lanes, <see cref="IntraTrial.Tries"/> of them busy): group = the
    /// macroblock's slot. B_PRED: the sixteen 4x4 sub-blocks, each in the best of the ten modes (the decoder's BuildEdges / Predict4x4) on the frame,
    /// which holds the sub-blocks before it reconstructed by the decoder's IdctAdd; the luma it writes over is put back at the end. A sub-block needs
    /// the ones to its left, above and above right, so the ones of equal column + 2 row, two at most, are searched at once: ten steps of two
    /// passes, a try for each sub-block and mode, then the best one's reconstruction. Each choice is priced with the bitstream's contexts.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 32)]
    public static void BPredKernel(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, ArrayView<byte> recs, ArrayView<long> costs,
        ArrayView<int> cands, ArrayView<int> q, ArrayView<byte> tables, ArrayView<int> cost, int curBase, int mbCols, int mbRows, int diag, int rowLo)
    {
        int slot = Grid.IdxX, lane = Group.IdxX, lanes = Group.DimX;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow, w = mbCols * 16;
        int seg = recs[((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size + Vp8MbRecord.Segment];
        int y1Dc = q[QArg.Y1Dc + seg], y1Ac = q[QArg.Y1Ac + seg];
        long lambda = q[QArg.Lambda + seg];
        bool key = q[QArg.KeyFrame] != 0;
        long shorts = IntraTrial.ShortsAt(mbCols, mbRows, slot), ints = IntraTrial.IntsAt(mbRows, slot), longs = IntraTrial.LongsAt(mbCols, mbRows, slot);
        var yPlane = frames.SubView(curBase, Vp8FrameLayout.LumaSize(mbCols, mbRows));
        for (int k = lane; k < 256; k += lanes) coeffs[shorts + IntraTrial.Saved + k] = yPlane[(mbRow * 16 + (k >> 4)) * w + mbCol * 16 + (k & 15)];
        var s = LocalMemory.Allocate<int>(64);
        // every lane keeps the macroblock's state from the sub-blocks' results: the modes (4 bits each), the contexts, the sums
        long bModes = 0, price = (lambda * YModeCost(tables, cost, Vp8MbRecord.BPred, key)) >> 8, tokensSum = 0;
        int ctx = NeighbourContexts(coeffs, recs, mbCols, mbRow, mbCol), any = 0;
        // the barriers sit at loop level: WGSL wants them in uniform control flow
        for (int pass = 0; pass < 20; pass++)
        {
            int step = pass >> 1, settle = pass & 1;
            int first = step < 3 ? 0 : (step - 2) >> 1, last = step >= 6 ? 3 : step >> 1, blocks = last - first + 1;
            for (int t = lane; t < (settle != 0 ? blocks : blocks * 10); t += lanes)
            {
                int n = settle != 0 ? t : t / 10, sr = first + n, sc = step - 2 * sr, i = sr * 4 + sc, x = mbCol * 16 + sc * 4, y = mbRow * 16 + sr * 4;
                int mode = t - n * 10;
                if (settle != 0)
                {
                    // the mode of least D + lambda R, the first of equal ones
                    mode = 0;
                    long least = costs[longs + IntraTrial.TryPrice + n * 10];
                    for (int m = 1; m < 10; m++)
                    {
                        long j = costs[longs + IntraTrial.TryPrice + n * 10 + m];
                        if (j < least) { least = j; mode = m; }
                    }
                }
                int tried = n * 10 + mode;
                long at = shorts + IntraTrial.TryLevels + tried * 16;
                Vp8FullReconKernel.BuildEdges(yPlane, w, mbCols, mbRow, mbCol, sr, sc, s);
                Vp8FullReconKernel.Predict4x4(s, mode);
                if (settle == 0)
                {
                    // the sub-block modes' probabilities: fixed in inter frames, by the modes above and to the left in key frames
                    int modeProbs = key ? KeyBModeProbs(recs, mbCols, mbRow, mbCol, sr, sc, bModes) : Vp8FullTables.BMode;
                    int nonZero = 0;
                    long d = CodeSubBlock(src, s, coeffs, at, x, y, w, y1Dc, y1Ac);
                    long tokens = (lambda * CostBlock(tables, cost, EstAt + 3 * 264, ((ctx >> sc) & 1) + ((ctx >> (LeftCtx + sr)) & 1), 0, coeffs, at, ref nonZero)) >> 8;
                    costs[longs + IntraTrial.TryPrice + tried] = d + tokens + ((lambda * BModeCost(tables, cost, modeProbs, mode)) >> 8);
                    costs[longs + IntraTrial.TryTokens + tried] = tokens;
                    cands[ints + IntraTrial.TryNonZero + tried] = nonZero;
                }
                else
                {
                    for (int k = 0; k < 16; k++) yPlane[(y + (k >> 2)) * w + x + (k & 3)] = (byte)s[Vp8FullReconKernel.ScPred + k];
                    Vp8FullReconKernel.IdctAdd(coeffs, at, (short)(coeffs[at] * y1Dc), y1Ac, s, yPlane, y * w + x, w);
                    for (int k = 0; k < 16; k++) coeffs[shorts + IntraTrial.BLevels + i * 16 + k] = coeffs[at + k];
                    costs[longs + IntraTrial.SubPrice + i] = costs[longs + IntraTrial.TryPrice + tried];
                    costs[longs + IntraTrial.SubTokens + i] = costs[longs + IntraTrial.TryTokens + tried];
                    cands[ints + IntraTrial.BNonZero + i] = cands[ints + IntraTrial.TryNonZero + tried];
                    cands[ints + IntraTrial.BMode + i] = mode;
                }
            }
            Group.Barrier();
            for (int n = 0; n < (settle != 0 ? blocks : 0); n++)
            {
                int sr = first + n, sc = step - 2 * sr, i = sr * 4 + sc, nonZero = cands[ints + IntraTrial.BNonZero + i];
                bModes |= (long)cands[ints + IntraTrial.BMode + i] << (4 * i);
                price += costs[longs + IntraTrial.SubPrice + i];
                tokensSum += costs[longs + IntraTrial.SubTokens + i];
                any |= nonZero;
                ctx = SetContext(ctx, sc, sr, nonZero);
            }
        }
        for (int k = lane; k < 256; k += lanes) yPlane[(mbRow * 16 + (k >> 4)) * w + mbCol * 16 + (k & 15)] = (byte)coeffs[shorts + IntraTrial.Saved + k];
        if (lane == 0)
        {
            costs[longs + IntraTrial.BPrice] = price;
            costs[longs + IntraTrial.BTokens] = tokensSum;
            cands[ints + IntraTrial.BAny] = any;
        }
    }

    /// <summary>
    /// The intra choice, third launch: thread = slot * 8 + mode (+ 4: chroma): the mode's D + lambda R and the tokens' part of it, with the
    /// contexts the bitstream will give them (<see cref="TokenRate"/>: the neighbours above and to the left are final here), a luma mode's Y2 block first.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraPriceKernel(Index1D index, ArrayView<short> coeffs, ArrayView<byte> recs, ArrayView<long> costs, ArrayView<int> cands, ArrayView<int> q,
        ArrayView<byte> tables, ArrayView<int> cost, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, slot = i >> 3, part = i & 7, mode = part & 3;
        bool chroma = part >= 4, key = q[QArg.KeyFrame] != 0;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow;
        int seg = recs[((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size + Vp8MbRecord.Segment];
        long lambda = q[QArg.Lambda + seg], levels = IntraTrial.LevelsAt(mbCols, mbRows, slot, mode), y2 = levels + 24 * 16;
        long ints = IntraTrial.IntsAt(mbRows, slot), longs = IntraTrial.LongsAt(mbCols, mbRows, slot), d = 0;
        int any = 0;
        for (int b = chroma ? 16 : 0; b < (chroma ? 24 : 16); b++)
        {
            long result = ints + IntraTrial.Blocks + (mode * 24 + b) * 2;
            d += cands[result];
            int dcAny = cands[result + 1];
            any |= dcAny & 1;
            if (!chroma) coeffs[y2 + b] = (short)(dcAny >> 1);
        }
        if (!chroma) d += CodeY2(coeffs, y2, q, seg, ref any);
        int ctx = NeighbourContexts(coeffs, recs, mbCols, mbRow, mbCol);
        long tokens = (lambda * TokenRate(tables, cost, coeffs, levels, true, ctx, chroma ? 17 : 0, chroma ? 25 : 17)) >> 8;
        int bits = chroma ? UvModeCost(tables, cost, mode, key) : YModeCost(tables, cost, mode, key);
        costs[longs + IntraTrial.Price + part] = d + tokens + ((lambda * bits) >> 8);
        costs[longs + IntraTrial.Tokens + part] = tokens;
        cands[ints + IntraTrial.Any + part] = any;
    }

    /// <summary>
    /// The intra choice, last launch: thread = slot * 25 + block (24: Y2): the best luma mode (B_PRED among them) and the best chroma mode against the macroblock's
    /// inter cost (costs[mb]; a key frame: "infinite"). Where intra is cheaper the macroblock becomes intra: the modes' levels, and (the Y2 thread) its
    /// record (LAST -> intra, the modes, the vectors 0); the decoder's intra pass then predicts and reconstructs it.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void IntraCommitKernel(Index1D index, ArrayView<short> coeffs, ArrayView<byte> recs, ArrayView<int> mvs, ArrayView<long> costs,
        ArrayView<int> cands, ArrayView<int> q, int mbCols, int mbRows, int diag, int rowLo)
    {
        int i = index, slot = i / 25, block = i - slot * 25;
        int mbRow = rowLo + slot, mbCol = diag - Vp8FullMeta.WaveRowWeight * mbRow, mb = mbRow * mbCols + mbCol;
        long rec = (long)mb * Vp8MbRecord.Size, lambda = q[QArg.Lambda + recs[rec + Vp8MbRecord.Segment]];
        long ints = IntraTrial.IntsAt(mbRows, slot), longs = IntraTrial.LongsAt(mbCols, mbRows, slot);
        int yMode = 0, uvMode = 0;
        long bestY = costs[longs + IntraTrial.Price], bestUv = costs[longs + IntraTrial.Price + IntraTrial.Modes];
        for (int m = 1; m < IntraTrial.Modes; m++)
        {
            long y = costs[longs + IntraTrial.Price + m], uv = costs[longs + IntraTrial.Price + IntraTrial.Modes + m];
            if (y < bestY) { bestY = y; yMode = m; }
            if (uv < bestUv) { bestUv = uv; uvMode = m; }
        }
        // the tokens' part of the cost apart: they are not coded when the whole macroblock has no coefficients
        long tokens = costs[longs + IntraTrial.Tokens + yMode];
        int anyY = cands[ints + IntraTrial.Any + yMode];
        bool bPred = q[QArg.BPred] != 0;
        if (bPred) bPred = costs[longs + IntraTrial.BPrice] < bestY;
        if (bPred)
        {
            bestY = costs[longs + IntraTrial.BPrice];
            tokens = costs[longs + IntraTrial.BTokens];
            anyY = cands[ints + IntraTrial.BAny];
        }
        tokens += costs[longs + IntraTrial.Tokens + IntraTrial.Modes + uvMode];
        int coded = anyY | cands[ints + IntraTrial.Any + IntraTrial.Modes + uvMode];
        long intra = bestY + bestUv;
        if (coded == 0) intra -= tokens;   // mb_skip_coeff: no tokens at all
        if (intra + 4 * lambda >= costs[mb]) return;   // inter stays

        long to = (long)mb * Vp8FullTokenKernel.CoeffsPerMb + block * 16;
        bool subBlock = bPred & (block < 16), none = bPred & (block == 24);   // B_PRED: each sub-block with its own DC, no Y2 block
        long from = subBlock ? IntraTrial.ShortsAt(mbCols, mbRows, slot) + IntraTrial.BLevels
            : IntraTrial.LevelsAt(mbCols, mbRows, slot, (block >= 16) & (block < 24) ? uvMode : yMode);
        for (int k = 0; k < 16; k++) coeffs[to + k] = none ? (short)0 : coeffs[from + block * 16 + k];
        if (block == 24)
        {
            recs[rec + Vp8MbRecord.RefFrame] = 0;
            recs[rec + Vp8MbRecord.YMode] = (byte)(bPred ? Vp8MbRecord.BPred : yMode);
            recs[rec + Vp8MbRecord.UvMode] = (byte)uvMode;
            recs[rec + Vp8MbRecord.HasCoef] = (byte)(coded != 0 ? 1 : 0);
            recs[rec + Vp8MbRecord.Skip] = (byte)(coded != 0 ? 0 : 1);
            // B_PRED: the chosen sub-block modes; a 16x16 mode: the ones it implies (libvpx: DC -> B_DC, V -> B_VE, H -> B_HE, TM -> B_TM)
            int implied = yMode == 1 ? 2 : yMode == 2 ? 3 : yMode == 3 ? 1 : 0;
            for (int k = 0; k < 16; k++) recs[rec + Vp8MbRecord.BModes + k] = (byte)(bPred ? cands[ints + IntraTrial.BMode + k] : implied);
            long mvb = (long)mb * Vp8MvRecord.Stride;
            for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = 0;
        }
    }

    /// <summary>The second pass of the forward 4x4 DCT at coeffs[<paramref name="at"/> ..], in place.</summary>
    private static void DctColumns(ArrayView<short> coeffs, long at)
    {
        for (int c = 0; c < 4; c++)
        {
            Vp8FrameSequentialEncodeKernel.FdctCol(coeffs[at + c], coeffs[at + 4 + c], coeffs[at + 8 + c], coeffs[at + 12 + c],
                out short o0, out short o1, out short o2, out short o3);
            coeffs[at + c] = o0; coeffs[at + 4 + c] = o1; coeffs[at + 8 + c] = o2; coeffs[at + 12 + c] = o3;
        }
    }

    /// <summary>
    /// One 4x4 luma sub-block (B_PRED: its own DC, quantized with y1Dc) coded against the prediction in s[ScPred ..]: the levels
    /// into coeffs[at .. at + 16), the quantizer's squared error returned.
    /// </summary>
    private static long CodeSubBlock(ArrayView<byte> src, ArrayView<int> s, ArrayView<short> coeffs, long at, int x0, int y0, int w,
        int y1Dc, int y1Ac)
    {
        for (int r = 0; r < 4; r++)
        {
            int o = (y0 + r) * w + x0, p = Vp8FullReconKernel.ScPred + r * 4;
            Vp8FrameSequentialEncodeKernel.FdctRow((short)(src[o] - s[p]), (short)(src[o + 1] - s[p + 1]), (short)(src[o + 2] - s[p + 2]),
                (short)(src[o + 3] - s[p + 3]), out short t0, out short t1, out short t2, out short t3);
            coeffs[at + r * 4] = t0; coeffs[at + r * 4 + 1] = t1; coeffs[at + r * 4 + 2] = t2; coeffs[at + r * 4 + 3] = t3;
        }
        DctColumns(coeffs, at);
        long d = 0;
        int any = 0;
        for (int k = 0; k < 16; k++) d += Quantize(coeffs, at + k, k == 0 ? y1Dc : y1Ac, ref any);
        return d;
    }

    /// <summary>The 16x16 (n 16) or 8x8 (n 8) DC prediction of a macroblock's plane at <paramref name="planeBase"/> (stride), by the decoder's rule.</summary>
    private static int Dc(ArrayView<byte> frames, int planeBase, int stride, int r, int c, int n)
    {
        int x0 = c * n, y0 = r * n, log2n = n == 16 ? 4 : 3, sum = 0;
        bool haveA = r > 0, haveL = c > 0;
        if (haveA) for (int i = 0; i < n; i++) sum += frames[planeBase + (y0 - 1) * stride + x0 + i];
        if (haveL) for (int i = 0; i < n; i++) sum += frames[planeBase + (y0 + i) * stride + x0 - 1];
        if (haveA & haveL) return (sum + n) >> (log2n + 1);
        if (haveA | haveL) return (sum + (n >> 1)) >> log2n;
        return 128;
    }

    /// <summary>
    /// The prediction at (x, y) of the plane at <paramref name="planeBase"/> (stride): <paramref name="mode"/> -1 the frame's pixel
    /// there (already predicted), else the decoder's 16x16 / 8x8 rule (Vp8FullReconKernel.PredictBlock: DC <paramref name="dc"/>,
    /// V, H, TM; above row 127, left column 129 outside the frame) for the block of size n at macroblock (r, c), read from the
    /// reconstructed neighbours without writing.
    /// </summary>
    private static int Pred(ArrayView<byte> frames, int planeBase, int stride, int x, int y, int mode, int dc, int r, int c, int n)
    {
        if (mode < 0) return frames[planeBase + y * stride + x];
        if (mode == 0) return dc;
        int x0 = c * n, y0 = r * n;
        bool haveA = r > 0, haveL = c > 0;
        int a = haveA ? frames[planeBase + (y0 - 1) * stride + x] : 127;
        if (mode == 1) return a;
        int l = haveL ? frames[planeBase + y * stride + x0 - 1] : 129;
        if (mode == 2) return l;
        int tl = haveA ? (haveL ? frames[planeBase + (y0 - 1) * stride + x0 - 1] : 129) : 127;
        int p = l + a - tl;
        return p < 0 ? 0 : (p > 255 ? 255 : p);
    }

    /// <summary>
    /// The luma of a macroblock coded against its prediction (<paramref name="mode"/>: -1 the frame's pixels, else a 16x16 mode
    /// with DC <paramref name="dc"/>): sixteen 4x4 DCTs (the key frame encoder's), their AC quantized with y1Ac, their DCs through
    /// the Walsh transform quantized with y2Dc / y2Ac, the levels into coeffs[cBase ..] (blocks 0 .. 15, Y2 = 24). Without
    /// <paramref name="hasY2"/> (SPLITMV) each block keeps its DC, quantized with y1Dc. Returns
    /// the quantizer's squared error in the 4x4 transform's units (4 times the pixels'); the tokens' rate is <see cref="TokenRate"/>'s.
    /// </summary>
    private static long CodeLuma(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long cBase, int curBase,
        int mbCols, int mbRow, int mbCol, int mode, int dc, bool hasY2, ArrayView<int> q, int seg, ref int any)
    {
        int w = mbCols * 16, y1Ac = q[QArg.Y1Ac + seg];
        long d = 0, y2 = cBase + 24 * 16;
        for (int b = 0; b < 16; b++)
        {
            long at = cBase + b * 16;
            Forward(frames, src, coeffs, at, curBase, 0, w, mbCol * 16 + (b & 3) * 4, mbRow * 16 + (b >> 2) * 4, mode, dc, mbRow, mbCol, 16);
            if (hasY2) { coeffs[y2 + b] = coeffs[at]; coeffs[at] = 0; }   // the DC, to the Walsh transform
            else { coeffs[y2 + b] = 0; d += Quantize(coeffs, at, q[QArg.Y1Dc + seg], ref any); }
            for (int k = 1; k < 16; k++) d += Quantize(coeffs, at + k, y1Ac, ref any);
        }
        return hasY2 ? d + CodeY2(coeffs, y2, q, seg, ref any) : d;
    }

    /// <summary>
    /// The 16 luma DCs at coeffs[<paramref name="y2"/> ..] through the Walsh transform (rows, then columns:
    /// Vp8FrameSequentialEncodeKernel.WalshAndQuantizeY2's order), quantized with y2Dc / y2Ac; the squared error in the luma blocks' units.
    /// </summary>
    private static long CodeY2(ArrayView<short> coeffs, long y2, ArrayView<int> q, int seg, ref int any)
    {
        for (int r = 0; r < 4; r++)
        {
            long o = y2 + r * 4;
            Vp8FrameSequentialEncodeKernel.WalshRow(coeffs[o], coeffs[o + 1], coeffs[o + 2], coeffs[o + 3], out short t0, out short t1, out short t2, out short t3);
            coeffs[o] = t0; coeffs[o + 1] = t1; coeffs[o + 2] = t2; coeffs[o + 3] = t3;
        }
        for (int c = 0; c < 4; c++)
        {
            Vp8FrameSequentialEncodeKernel.WalshCol(coeffs[y2 + c], coeffs[y2 + 4 + c], coeffs[y2 + 8 + c], coeffs[y2 + 12 + c], out short t0, out short t1, out short t2, out short t3);
            coeffs[y2 + c] = t0; coeffs[y2 + 4 + c] = t1; coeffs[y2 + 8 + c] = t2; coeffs[y2 + 12 + c] = t3;
        }
        // a Y2 level's error in the luma blocks' units: the 4x4 DCT and the Walsh transform each scale by twice the orthonormal
        // transform, so a Y2 error carries 16 times its pixels' squared error and a luma coefficient's 4 times: a quarter of it
        long y2Err = 0;
        for (int k = 0; k < 16; k++) y2Err += Quantize(coeffs, y2 + k, k == 0 ? q[QArg.Y2Dc + seg] : q[QArg.Y2Ac + seg], ref any);
        return y2Err >> 2;
    }

    /// <summary>The chroma of a macroblock (U and V in <paramref name="mode"/>: -1 the frame's pixels, else an 8x8 mode), as <see cref="CodeLuma"/>: blocks 16 .. 23.</summary>
    private static long CodeChroma(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long cBase, int curBase,
        int mbCols, int mbRows, int mbRow, int mbCol, int mode, ArrayView<int> q, int seg, ref int any)
    {
        int cw = mbCols * 8, uvDc = q[QArg.UvDc + seg], uvAc = q[QArg.UvAc + seg];
        long d = 0;
        int uOff = (int)Vp8FrameLayout.UOffset(mbCols, mbRows), vOff = (int)Vp8FrameLayout.VOffset(mbCols, mbRows);
        int dcU = mode == 0 ? Dc(frames, curBase + uOff, cw, mbRow, mbCol, 8) : 0;
        int dcV = mode == 0 ? Dc(frames, curBase + vOff, cw, mbRow, mbCol, 8) : 0;
        for (int b = 0; b < 8; b++)
        {
            int k4 = b & 3, off = b < 4 ? uOff : vOff;
            long at = cBase + (16 + b) * 16;
            Forward(frames, src, coeffs, at, curBase + off, off, cw, mbCol * 8 + (k4 & 1) * 4, mbRow * 8 + (k4 >> 1) * 4, mode, b < 4 ? dcU : dcV, mbRow, mbCol, 8);
            for (int k = 0; k < 16; k++) d += Quantize(coeffs, at + k, k == 0 ? uvDc : uvAc, ref any);
        }
        return d;
    }

    /// <summary>A bit's cost in 1/256 bits on probability p (of a 0).</summary>
    private static int BitCost(ArrayView<int> cost, int p, int bit) => cost[bit != 0 ? 256 - p : p];

    /// <summary>
    /// A 16x16 luma mode's (or B_PRED's) cost in 1/256 bits: on vp8_ymode_tree with the last frame's probabilities
    /// (WriteMacroblock's), or on a key frame's kf_ymode_tree (WriteKeyMacroblock's).
    /// </summary>
    private static int YModeCost(ArrayView<byte> tables, ArrayView<int> cost, int y, bool key)
    {
        if (key)
        {
            int pk = Vp8FullTables.KfY;
            if (y == Vp8MbRecord.BPred) return BitCost(cost, tables[pk + 0], 0);
            int k = BitCost(cost, tables[pk + 0], 1) + BitCost(cost, tables[pk + 1], y <= 1 ? 0 : 1);
            return k + (y <= 1 ? BitCost(cost, tables[pk + 2], y) : BitCost(cost, tables[pk + 3], y - 2));
        }
        int py = ModeProbsAt + YModeSlot;
        int c = BitCost(cost, tables[py + 0], y == 0 ? 0 : 1);
        if (y == 0) return c;
        c += BitCost(cost, tables[py + 1], y <= 2 ? 0 : 1);
        return c + (y <= 2 ? BitCost(cost, tables[py + 2], y - 1) : BitCost(cost, tables[py + 3], y - 3));
    }

    /// <summary>A chroma mode's cost in 1/256 bits on vp8_uv_mode_tree with the last frame's or the key frame probabilities.</summary>
    private static int UvModeCost(ArrayView<byte> tables, ArrayView<int> cost, int uv, bool key)
    {
        int pu = key ? Vp8FullTables.KfUv : ModeProbsAt + UvModeSlot;
        int c = BitCost(cost, tables[pu + 0], uv == 0 ? 0 : 1);
        if (uv == 0) return c;
        c += BitCost(cost, tables[pu + 1], uv == 1 ? 0 : 1);
        return uv == 1 ? c : c + BitCost(cost, tables[pu + 2], uv - 2);
    }

    /// <summary>
    /// Where a key frame sub-block's mode probabilities are (kf_bmode_prob[above][left], WriteKeyMacroblock's contexts): the modes
    /// above and to the left, from <paramref name="bModes"/> (this macroblock's so far, 4 bits each) or the finished neighbours'
    /// records, B_DC outside the frame.
    /// </summary>
    private static int KeyBModeProbs(ArrayView<byte> recs, int mbCols, int mbRow, int mbCol, int sr, int sc, long bModes)
    {
        long rec = ((long)mbRow * mbCols + mbCol) * Vp8MbRecord.Size;
        int above = 0, left = 0;
        if (sr > 0) above = (int)((bModes >> (4 * ((sr - 1) * 4 + sc))) & 15);
        else if (mbRow > 0) above = recs[rec - (long)mbCols * Vp8MbRecord.Size + Vp8MbRecord.BModes + 12 + sc];
        if (sc > 0) left = (int)((bModes >> (4 * (sr * 4 + sc - 1))) & 15);
        else if (mbCol > 0) left = recs[rec - Vp8MbRecord.Size + Vp8MbRecord.BModes + sr * 4 + 3];
        return Vp8FullTables.KfB + (above * 10 + left) * 9;
    }

    /// <summary>A sub-block mode's cost in 1/256 bits on vp8_bmode_tree with the probabilities at tables[pb ..] (WriteBMode's path).</summary>
    private static int BModeCost(ArrayView<byte> tables, ArrayView<int> cost, int pb, int mode)
    {
        int c = BitCost(cost, tables[pb + 0], mode == 0 ? 0 : 1);
        if (mode == 0) return c;
        c += BitCost(cost, tables[pb + 1], mode == 1 ? 0 : 1);
        if (mode == 1) return c;
        c += BitCost(cost, tables[pb + 2], mode == 2 ? 0 : 1);
        if (mode == 2) return c;
        int right = (mode == 4) | (mode >= 7) ? 1 : 0;
        c += BitCost(cost, tables[pb + 3], right);
        if (right == 0)
        {
            c += BitCost(cost, tables[pb + 4], mode == 3 ? 0 : 1);
            return mode == 3 ? c : c + BitCost(cost, tables[pb + 5], mode - 5);
        }
        c += BitCost(cost, tables[pb + 6], mode == 4 ? 0 : 1);
        if (mode == 4) return c;
        c += BitCost(cost, tables[pb + 7], mode == 7 ? 0 : 1);
        return mode == 7 ? c : c + BitCost(cost, tables[pb + 8], mode - 8);
    }

    /// <summary>Token contexts packed in an int: the nine above flags at 0 (4 luma, 2 U, 2 V, Y2), the nine left ones here.</summary>
    private const int LeftCtx = 9;

    /// <summary>The packed contexts after a block with (1) or without (0) coefficients at above flag <paramref name="ai"/>, left flag <paramref name="li"/>.</summary>
    private static int SetContext(int ctx, int ai, int li, int nonZero)
        => (ctx & ~((1 << ai) | (1 << (LeftCtx + li)))) | (nonZero << ai) | (nonZero << (LeftCtx + li));

    /// <summary>1 if a block's levels at coeffs[at ..] have a non-zero one (a luma block after a Y2 block holds 0 at its DC).</summary>
    private static int NonZero(ArrayView<short> coeffs, long at)
    {
        int any = 0;
        for (int k = 0; k < 16; k++) any |= (int)coeffs[at + k];
        return any != 0 ? 1 : 0;
    }

    /// <summary>
    /// The token contexts a macroblock starts with: from the levels of the finished macroblocks above and to its left (a skipped one's
    /// are all 0, as it clears its contexts); the Y2 flag from the nearest one of its column / row that has a Y2 block.
    /// </summary>
    private static int NeighbourContexts(ArrayView<short> coeffs, ArrayView<byte> recs, int mbCols, int mbRow, int mbCol)
    {
        long mb = (long)mbRow * mbCols + mbCol;
        int ctx = 0;
        if (mbRow > 0)
        {
            long at = (mb - mbCols) * Vp8FullTokenKernel.CoeffsPerMb;
            for (int k = 0; k < 4; k++) ctx |= NonZero(coeffs, at + (12 + k) * 16) << k;
            for (int k = 0; k < 4; k++) ctx |= NonZero(coeffs, at + (18 + (k >> 1) * 4 + (k & 1)) * 16) << (4 + k);
        }
        if (mbCol > 0)
        {
            long at = (mb - 1) * Vp8FullTokenKernel.CoeffsPerMb;
            for (int k = 0; k < 4; k++) ctx |= NonZero(coeffs, at + (k * 4 + 3) * 16) << (LeftCtx + k);
            for (int k = 0; k < 4; k++) ctx |= NonZero(coeffs, at + (17 + (k >> 1) * 4 + (k & 1) * 2) * 16) << (LeftCtx + 4 + k);
        }
        bool found = false;
        for (int r = mbRow - 1; (r >= 0) & !found; r--)
        {
            long k = (long)r * mbCols + mbCol;
            found = HasY2(recs[k * Vp8MbRecord.Size + Vp8MbRecord.YMode]);
            if (found) ctx |= NonZero(coeffs, k * Vp8FullTokenKernel.CoeffsPerMb + 24 * 16) << 8;
        }
        found = false;
        for (int c = mbCol - 1; (c >= 0) & !found; c--)
        {
            long k = (long)mbRow * mbCols + c;
            found = HasY2(recs[k * Vp8MbRecord.Size + Vp8MbRecord.YMode]);
            if (found) ctx |= NonZero(coeffs, k * Vp8FullTokenKernel.CoeffsPerMb + 24 * 16) << (LeftCtx + 8);
        }
        return ctx;
    }

    /// <summary>Whether a macroblock of this luma mode has a Y2 block (all but B_PRED and SPLITMV).</summary>
    private static bool HasY2(int yMode) => (yMode != Vp8MbRecord.BPred) & (yMode != Vp8MbRecord.SplitMv);

    /// <summary>
    /// The token cost in 1/256 bits of a macroblock's blocks <paramref name="from"/> .. <paramref name="to"/> - 1 (WriteTokens' order: 0 Y2,
    /// 1 .. 16 luma, 17 .. 24 chroma; a macroblock without a Y2 block starts at 1) with their contexts, starting from the neighbours'
    /// (<see cref="NeighbourContexts"/>), on the estimate at EstAt: the probabilities this frame's inter residual chooses, as the
    /// decisions cannot know the final ones.
    /// </summary>
    private static int TokenRate(ArrayView<byte> tables, ArrayView<int> cost, ArrayView<short> coeffs, long cBase, bool hasY2, int ctx, int from, int to)
    {
        int rate = 0;
        for (int b = from; b < to; b++)
        {
            BlockOf(b, hasY2, out int type, out int first, out int ai, out int li, out int block);
            int nonZero = 0;
            rate += CostBlock(tables, cost, EstAt + type * 264, ((ctx >> ai) & 1) + ((ctx >> (LeftCtx + li)) & 1), first, coeffs, cBase + block * 16, ref nonZero);
            ctx = SetContext(ctx, ai, li, nonZero);
        }
        return rate;
    }

    /// <summary>
    /// A block's tokens priced in 1/256 bits on the probabilities at tables[probsAt ..] (as Vp8CoefBlockEncoderGpu.Encode walks them,
    /// <see cref="CountBlock"/>'s mirror; <paramref name="ctx"/>: how many of the blocks above and to the left have coefficients; the
    /// sign and extra bits at a bit each). <paramref name="nonZero"/>: 1 if this block has coefficients (its neighbours' context), else 0.
    /// </summary>
    private static int CostBlock(ArrayView<byte> tables, ArrayView<int> cost, int probsAt, int ctx, int first, ArrayView<short> coeffs, long at, ref int nonZero)
    {
        var consts = tables.SubView(Vp8FullTables.Total, Vp8CoefBlockEncoderGpu.ConstsTotalBytes);
        int eob = EndOfBlock(consts, coeffs, at, first);
        int row = probsAt + consts[Vp8CoefBlockEncoderGpu.BandsOffset + first] * 33 + ctx * 11;
        nonZero = eob > first ? 1 : 0;
        int c = BitCost(cost, tables[row], nonZero);   // at most 16 levels of 6 decisions and 12 bits: far inside an int
        for (int n = first + 1; n <= eob; n++)
        {
            int v = coeffs[at + consts[Vp8CoefBlockEncoderGpu.ZigzagOffset + (n - 1)]], a = v < 0 ? -v : v;
            for (int path = TokenPath(a); path != 0; path >>= 5) c += BitCost(cost, tables[row + ((path & 31) >> 1)], path & 1);
            c += TokenExtraBits(a) * 256;
            row = probsAt + consts[Vp8CoefBlockEncoderGpu.BandsOffset + n] * 33 + (a > 1 ? 2 : a) * 11;
            if ((a != 0) & (n < 16)) c += BitCost(cost, tables[row], n == eob ? 0 : 1);
        }
        return c;
    }

    /// <summary>One coefficient quantized in place (Vp8FrameSequentialEncodeKernel.QuantS's rounding); its squared error.</summary>
    private static long Quantize(ArrayView<short> coeffs, long at, int step, ref int any)
    {
        int v = coeffs[at];
        short level = Vp8FrameSequentialEncodeKernel.QuantS(v, step);
        coeffs[at] = level;
        long e = v - (long)level * step;
        int lv = level < 0 ? -level : level;
        any |= lv != 0 ? 1 : 0;
        return e * e;
    }

    /// <summary>The forward 4x4 DCT of source - prediction (<see cref="Pred"/>) at (x0, y0) of a plane (stride), into coeffs[at ..] raster.</summary>
    private static void Forward(ArrayView<byte> frames, ArrayView<byte> src, ArrayView<short> coeffs, long at, int predBase, int srcBase, int stride,
        int x0, int y0, int mode, int dc, int mbRow, int mbCol, int n)
    {
        for (int r = 0; r < 4; r++)
        {
            int y = y0 + r, o = y * stride + x0;
            Vp8FrameSequentialEncodeKernel.FdctRow(
                (short)(src[srcBase + o] - Pred(frames, predBase, stride, x0, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 1] - Pred(frames, predBase, stride, x0 + 1, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 2] - Pred(frames, predBase, stride, x0 + 2, y, mode, dc, mbRow, mbCol, n)),
                (short)(src[srcBase + o + 3] - Pred(frames, predBase, stride, x0 + 3, y, mode, dc, mbRow, mbCol, n)),
                out short t0, out short t1, out short t2, out short t3);
            coeffs[at + r * 4] = t0; coeffs[at + r * 4 + 1] = t1; coeffs[at + r * 4 + 2] = t2; coeffs[at + r * 4 + 3] = t3;
        }
        DctColumns(coeffs, at);
    }

    /// <summary>
    /// Thread = one row of the picture (luma rows, then U's, then V's, cropped to <paramref name="width"/> x <paramref name="height"/>):
    /// its squared error between the Vp8FrameLayout frame at <paramref name="frameBase"/> in <paramref name="frames"/> and the source
    /// (<paramref name="src"/>, the same layout), into <paramref name="sums"/>[<paramref name="sumAt"/> + row] (a row's sum fits an
    /// int: 16383 x 255^2). Scores a loop filter level (V3).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void RowSseKernel(Index1D index, ArrayView<byte> frames, ArrayView<byte> src, ArrayView<int> sums,
        int frameBase, int sumAt, int mbCols, int mbRows, int width, int height)
    {
        int row = index;
        int ch = (height + 1) >> 1, cw = (width + 1) >> 1;
        int at, n;
        if (row < height) { at = row * mbCols * 16; n = width; }
        else
        {
            int k = row - height, plane = k < ch ? 0 : 1, r = plane == 0 ? k : k - ch;
            at = (int)(plane == 0 ? Vp8FrameLayout.UOffset(mbCols, mbRows) : Vp8FrameLayout.VOffset(mbCols, mbRows)) + r * mbCols * 8;
            n = cw;
        }
        int sse = 0;
        for (int x = 0; x < n; x++)
        {
            int d = frames[frameBase + at + x] - src[at + x];
            sse += d * d;
        }
        sums[sumAt + row] = sse;
    }

    /// <summary>
    /// One thread: of <paramref name="candidates"/> loop filter levels (<paramref name="levels"/>), the one whose filtered frame has
    /// the least squared error (each candidate's <paramref name="rows"/> row sums in <paramref name="sums"/>, added in 64 bits;
    /// a tie keeps the lower level) into meta[FilterLevel]: the level the frame's header signals and its reconstruction gets.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PickLevelKernel(Index1D i, ArrayView<int> sums, ArrayView<int> levels, ArrayView<int> meta, int candidates, int rows)
    {
        if (i != 0) return;
        long best = long.MaxValue;
        int level = 0;
        for (int c = 0; c < candidates; c++)
        {
            long total = 0;
            for (int r = 0; r < rows; r++) total += sums[(long)c * rows + r];
            if (total < best) { best = total; level = levels[c]; }
        }
        meta[Vp8FullMeta.FilterLevel] = level;
    }

    /// <summary>Thread = one macroblock: its segment (V4d; <paramref name="map"/>, a byte a macroblock from <paramref name="mapStart"/> on) into its record, where every later kernel reads it.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void SegmentKernel(Index1D mb, ArrayView<byte> recs, ArrayView<byte> map, int mapStart)
        => recs[(long)(int)mb * Vp8MbRecord.Size + Vp8MbRecord.Segment] = (byte)(map[mapStart + mb] & 3);

    /// <summary>
    /// Thread = one macroblock: its activity into <paramref name="activity"/>: log2 of the source luma's squared deviation from the macroblock's mean
    /// (plus 1), in 1/16 octaves (linear between the powers of two).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ActivityKernel(Index1D index, ArrayView<byte> src, ArrayView<int> activity, int mbCols)
    {
        int mb = index;
        int row = mb / mbCols, col = mb - row * mbCols, w = mbCols * 16;
        int sum = 0, squares = 0;
        for (int k = 0; k < 256; k++)
        {
            int p = src[(row * 16 + (k >> 4)) * w + col * 16 + (k & 15)];
            sum += p;
            squares += p * p;
        }
        activity[mb] = SixteenthOctaves(squares - (int)(((long)sum * sum) >> 8) + 1);   // at most 256 x 255^2 / 4: under 2^23
    }

    /// <summary>log2 of <paramref name="v"/> (1 .. 2^24 - 1) in 1/16, linear between the powers of two.</summary>
    internal static int SixteenthOctaves(int v)
    {
        int octave = 0;
        for (int k = 1; k < 24; k++) octave += (v >> k) != 0 ? 1 : 0;
        int fraction = octave >= 4 ? (v >> (octave - 4)) & 15 : (v << (4 - octave)) & 15;
        return octave * 16 + fraction;
    }

    /// <summary>One thread: the frame's mean activity into activity[<paramref name="mbs"/>].</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void MeanActivityKernel(Index1D i, ArrayView<int> activity, int mbs)
    {
        if (i != 0) return;
        long sum = 0;
        for (int k = 0; k < mbs; k++) sum += activity[k];
        activity[mbs] = (int)(sum / mbs);
    }

    /// <summary>
    /// Thread = one macroblock: its segment by activity into <paramref name="map"/>: 0 more than two octaves under the frame's mean (flat: errors
    /// show), 1 under it, 2 up to two octaves over it, 3 more (busy: errors hide).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ActivityMapKernel(Index1D mb, ArrayView<int> activity, ArrayView<byte> map, int mbs)
    {
        int d = activity[mb] - activity[mbs];
        map[mb] = (byte)(d < -32 ? 0 : d < 0 ? 1 : d <= 32 ? 2 : 3);
    }

    /// <summary>Thread = one macroblock: ZEROMV on LAST, skipped (no coefficients), its vectors 0.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void ZeroMvKernel(Index1D mb, ArrayView<byte> recs, ArrayView<int> mvs)
    {
        long rec = (long)(int)mb * Vp8MbRecord.Size;
        for (int k = 0; k < Vp8MbRecord.Size; k++) recs[rec + k] = 0;
        recs[rec + Vp8MbRecord.YMode] = Vp8MbRecord.ZeroMv;
        recs[rec + Vp8MbRecord.RefFrame] = 1;
        recs[rec + Vp8MbRecord.Skip] = 1;
        long mvb = (long)(int)mb * Vp8MvRecord.Stride;
        for (int k = 0; k < Vp8MvRecord.Stride; k++) mvs[mvb + k] = 0;
    }
}
