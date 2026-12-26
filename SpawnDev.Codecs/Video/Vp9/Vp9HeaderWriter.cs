// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libvpx: BSD-3-Clause).
//
// The uncompressed header of a VP9 frame: the counterpart of Decoder/Vp9HeaderReader (libvpx v1.17.0 vp9_decodeframe.c read_uncompressed_header), from the same
// description of a frame (Vp9FrameInfo). The host writes it: everything in it is known there but the compressed header's length, which PlaceLengthKernel puts in on
// the accelerator. The compressed header: Vp9ProbabilityUpdate.

using ILGPU;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>The loop filter's level deltas a decoder holds: by reference (intra, LAST, GOLDEN, ALTREF), then for the zero vector and for every other one.</summary>
internal readonly record struct Vp9HeldDeltas(int Intra, int Last, int Golden, int AltRef, int Zero, int Moving)
{
    /// <summary>What decoders hold after a key frame's, an intra-only or an error resilient frame's first bits (vp9_setup_past_independence).</summary>
    public static readonly Vp9HeldDeltas Default = new(1, 0, -1, -1, 0, 0);

    public static Vp9HeldDeltas From(Vp9LoopFilterInfo f) => new(f.RefDeltas[0], f.RefDeltas[1], f.RefDeltas[2], f.RefDeltas[3], f.ModeDeltas[0], f.ModeDeltas[1]);

    public int[] ToArray() => new[] { Intra, Last, Golden, AltRef, Zero, Moving };
}

internal static class Vp9HeaderWriter
{
    /// <summary>Room for every header: with all of the segments' features and explicit sizes it stays below 80 bytes.</summary>
    public const int MaxBytes = 128;

    // SEG_LVL_ALT_Q, ALT_LF, REF_FRAME, SKIP: the bits of their data, and whether a sign follows
    private static readonly int[] SegmentFeatureBits = { 8, 6, 2, 0 };
    private static readonly bool[] SegmentFeatureSigned = { true, true, false, false };

    /// <summary>
    /// The header of the frame <paramref name="h"/> (its first partition size is ignored) and the bit where the 16 bits of the compressed header's length belong.
    /// <paramref name="slots"/>: the slots of LAST, GOLDEN and ALTREF (inter frames). An inter frame's size is that of the first reference which has it
    /// (<see cref="Vp9FrameInfo.RefSizes"/>), else written out. <paramref name="held"/>: the loop filter deltas decoders hold, before and after the frame: only
    /// those that differ are sent.
    /// </summary>
    public static (byte[] Bytes, int LengthAt) Write(Vp9FrameInfo h, int[] slots, ref Vp9HeldDeltas held)
    {
        if (h.IntraOnly && (h.ShowFrame || h.FrameType == 0)) throw new ArgumentException("An intra-only frame is a hidden frame that is no key frame.", nameof(h));
        var w = new Av1BitWriter();   // most significant bit first, as VP9's headers are
        w.WriteBits(2, 2);   // frame_marker
        w.WriteBits(h.Profile & 1, 1);
        w.WriteBits(h.Profile >> 1, 1);
        if (h.Profile > 2) w.WriteBits(0, 1);
        w.WriteFlag(false);   // show_existing_frame
        w.WriteBits(h.FrameType, 1);
        w.WriteFlag(h.ShowFrame);
        w.WriteFlag(h.ErrorResilient);
        if (h.FrameType == 0)
        {
            SyncCode(w);
            ColorConfig(w, h);
            FrameSize(w, h);
            RenderSize(w, h);
        }
        else
        {
            if (!h.ShowFrame) w.WriteFlag(h.IntraOnly);
            if (!h.ErrorResilient) w.WriteBits(h.ResetFrameContext, 2);
            if (h.IntraOnly)
            {
                SyncCode(w);
                if (h.Profile > 0) ColorConfig(w, h);   // profile 0: BT.601, studio range, 4:2:0, 8 bits
                w.WriteBits(h.RefreshFrameFlags, 8);
                FrameSize(w, h);
                RenderSize(w, h);
            }
            else
            {
                w.WriteBits(h.RefreshFrameFlags, 8);
                for (int r = 0; r < 3; r++)
                {
                    w.WriteBits(slots[r], 3);
                    w.WriteBits(h.SignBias[1 + r], 1);
                }
                bool found = false;
                for (int r = 0; r < 3 && !found; r++)
                {
                    found = h.RefSizes[r] == (h.Width, h.Height);
                    w.WriteFlag(found);
                }
                if (!found) FrameSize(w, h);
                RenderSize(w, h);
                w.WriteFlag(h.AllowHighPrecisionMv);
                w.WriteFlag(h.InterpFilter == Vp9Interp.Switchable);
                if (h.InterpFilter != Vp9Interp.Switchable)
                    w.WriteBits(h.InterpFilter switch { Vp9Interp.EightTapSmooth => 0, Vp9Interp.EightTap => 1, Vp9Interp.EightTapSharp => 2, _ => 3 }, 2);
            }
        }
        if (!h.ErrorResilient)
        {
            w.WriteFlag(h.RefreshFrameContext);
            w.WriteFlag(h.FrameParallel);
        }
        // a frame that starts from the defaults has context 0 whatever it says here: the number then is the one ResetFrameContext 2 resets
        bool resets = h.IsIntraOnlyFrame || h.ErrorResilient;
        w.WriteBits(resets ? h.ContextResetIdx : h.FrameContextIdx, 2);
        if (resets) held = Vp9HeldDeltas.Default;
        LoopFilter(w, h.LoopFilter, ref held);
        w.WriteBits(h.BaseQIndex, 8);
        foreach (int delta in new[] { h.YDcDeltaQ, h.UvDcDeltaQ, h.UvAcDeltaQ })
        {
            w.WriteFlag(delta != 0);
            if (delta != 0) Signed(w, delta, 4);
        }
        Segmentation(w, h.Segmentation);
        TileInfo(w, h);
        int lengthAt = w.BitPosition;
        w.WriteBits(0, 16);
        w.ByteAlign();
        return (w.ToArray(), lengthAt);
    }

    private static void SyncCode(Av1BitWriter w)
    {
        w.WriteBits(0x49, 8);
        w.WriteBits(0x83, 8);
        w.WriteBits(0x42, 8);
    }

    private static void ColorConfig(Av1BitWriter w, Vp9FrameInfo h)
    {
        bool sampling = (h.Profile & 1) != 0;   // profiles 1 and 3: every chroma format but 4:2:0
        if (h.Profile >= 2) w.WriteFlag(h.BitDepth == 12);
        w.WriteBits(h.ColorSpace, 3);
        if (h.ColorSpace != 7)   // sRGB: 4:4:4 at full range
        {
            w.WriteBits(h.ColorRange, 1);
            if (sampling)
            {
                w.WriteBits(h.SubsamplingX, 1);
                w.WriteBits(h.SubsamplingY, 1);
            }
        }
        else if (!sampling) throw new ArgumentException("sRGB (colour space 7) is 4:4:4: profile 1 or 3.", nameof(h));
        if (sampling) w.WriteBits(0, 1);
    }

    private static void FrameSize(Av1BitWriter w, Vp9FrameInfo h)
    {
        w.WriteBits(h.Width - 1, 16);
        w.WriteBits(h.Height - 1, 16);
    }

    private static void RenderSize(Av1BitWriter w, Vp9FrameInfo h)
    {
        bool other = h.RenderWidth != h.Width || h.RenderHeight != h.Height;
        w.WriteFlag(other);
        if (!other) return;
        w.WriteBits(h.RenderWidth - 1, 16);
        w.WriteBits(h.RenderHeight - 1, 16);
    }

    private static void LoopFilter(Av1BitWriter w, Vp9LoopFilterInfo f, ref Vp9HeldDeltas held)
    {
        w.WriteBits(f.Level, 6);
        w.WriteBits(f.Sharpness, 3);
        w.WriteFlag(f.DeltaEnabled);
        if (!f.DeltaEnabled) return;   // decoders keep what they hold
        var next = Vp9HeldDeltas.From(f);
        w.WriteFlag(next != held);
        if (next == held) return;
        foreach (var (now, before) in next.ToArray().Zip(held.ToArray()))
        {
            w.WriteFlag(now != before);
            if (now != before) Signed(w, now, 6);
        }
        held = next;
    }

    private static void Segmentation(Av1BitWriter w, Vp9SegmentationInfo s)
    {
        w.WriteFlag(s.Enabled);
        if (!s.Enabled) return;
        w.WriteFlag(s.UpdateMap);
        if (s.UpdateMap)
        {
            foreach (byte p in s.TreeProbs) Probability(p);
            w.WriteFlag(s.TemporalUpdate);
            if (s.TemporalUpdate)
                foreach (byte p in s.PredProbs) Probability(p);
        }
        w.WriteFlag(s.UpdateData);
        if (!s.UpdateData) return;
        w.WriteFlag(s.AbsDelta);
        for (int segment = 0; segment < 8; segment++)
            for (int feature = 0; feature < 4; feature++)
            {
                bool on = ((s.FeatureMask[segment] >> feature) & 1) != 0;
                w.WriteFlag(on);
                if (!on) continue;
                int data = s.FeatureData[segment, feature];
                w.WriteBits(Math.Abs(data), SegmentFeatureBits[feature]);
                if (SegmentFeatureSigned[feature]) w.WriteFlag(data < 0);
            }

        void Probability(byte p)
        {
            w.WriteFlag(p != 255);
            if (p != 255) w.WriteBits(p, 8);
        }
    }

    private static void TileInfo(Av1BitWriter w, Vp9FrameInfo h)
    {
        var (min, max) = Vp9TileInfoParser.GetTileNBits((h.Width + 7) >> 3);
        if (h.Log2TileCols < min || h.Log2TileCols > max || h.Log2TileRows is < 0 or > 2)
            throw new ArgumentException($"{h.Width} pixels allow {1 << min} to {1 << max} tile columns, and there are 1, 2 or 4 tile rows.", nameof(h));
        for (int i = min; i < h.Log2TileCols; i++) w.WriteFlag(true);
        if (h.Log2TileCols < max) w.WriteFlag(false);
        w.WriteFlag(h.Log2TileRows > 0);
        if (h.Log2TileRows > 0) w.WriteFlag(h.Log2TileRows > 1);
    }

    private static void Signed(Av1BitWriter w, int value, int bits)
    {
        w.WriteBits(Math.Abs(value), bits);
        w.WriteFlag(value < 0);
    }

    /// <summary>
    /// One thread: puts the compressed header's length (<paramref name="compressedLen"/>[0]) into the 16 zero bits of <paramref name="header"/> from bit
    /// <paramref name="lengthAt"/> on, and the header's own length, <paramref name="bytes"/>, to <paramref name="headerLen"/>[0].
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void PlaceLengthKernel(Index1D index, ArrayView<byte> header, ArrayView<long> compressedLen, ArrayView<long> headerLen, int lengthAt, int bytes)
    {
        int first = lengthAt >> 3, used = lengthAt & 7;
        int bits = ((int)compressedLen[0] & 0xFFFF) << (8 - used);   // over three bytes, the first one's in front
        header[first] = (byte)(header[first] | (bits >> 16));
        header[first + 1] = (byte)((bits >> 8) & 0xFF);
        if (used != 0) header[first + 2] = (byte)(header[first + 2] | (bits & 0xFF));
        headerLen[0] = bytes;
    }
}
