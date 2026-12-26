// Tests for MP3 files of a sound that comes in parts (Mp3EncoderStream), and of one that is on the accelerator.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Mp3;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>The file of a sound handed over in parts of so many samples (the last one ends with the sound), and the most frames that came at once.</summary>
    private static async Task<(byte[] File, int Calls)> Mp3InPartsAsync(Mp3EncoderGpu enc, ArrayView<float> sound, int channels, int rate, Mp3EncodeOptions options, IEnumerable<int> parts, int framesPerRun)
    {
        using var stream = await enc.OpenStreamAsync(channels, rate, options);
        if (framesPerRun > 0) stream.FramesPerRun = framesPerRun;
        var frames = new List<byte>();
        long samples = sound.Length / channels, at = 0;
        int calls = 0;
        foreach (int part in parts)
        {
            if (at == samples) break;
            long take = Math.Min(part, samples - at);
            var view = sound.SubView(at * channels, take * channels);
            if (OperatingSystem.IsBrowser() && (calls & 1) != 0)
            {
                using var js = await stream.EncodeToUint8ArrayAsync(view);
                frames.AddRange(js.ReadBytes());
            }
            else frames.AddRange(await stream.EncodeAsync(view));
            at += take;
            calls++;
            True(stream.Opening is null && stream.Samples == at, "the stream counts its samples, and has no opening before its end");
        }
        frames.AddRange(await stream.FinishAsync());
        True(stream.Opening!.Length == stream.OpeningLength, $"an opening of {stream.Opening.Length} bytes where {stream.OpeningLength} were kept free");
        return (stream.Opening.Concat(frames).ToArray(), calls);
    }

    /// <summary>
    /// A sound in parts gives the same file however it is divided: as a whole, in parts of 0 to 7000 samples by chance, and with 3 frames at a time in the encoder. Without the bit reservoir that is
    /// the file of the whole sound, byte for byte. With it, the file has the same frames and length, the Info frame says the same, its CRC is the audio's, and it sounds as good. MPEG-1, 2 and
    /// 2.5, one and two channels, small frames that main data reaches far back from, and free format.
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderStream_AnyParts_GiveTheSameFile()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            using var decoder = new Mp3DecoderGpu(acc);
            var failures = new List<string>();
            foreach (var (rate, channels, busy, options) in new (int, int, bool, Mp3EncodeOptions)[]
            {
                (24000, 1, false, new() { BitrateKbps = 96 }),
                (44100, 2, true, new() { BitrateKbps = 128, WriteId3 = false }),
                (22050, 2, false, new() { BitrateKbps = 24 }),
                (8000, 1, true, new() { BitrateKbps = 8 }),
                (48000, 2, false, new() { BitrateKbps = 160, BitReservoir = false, Crc = true, MixedBlocks = true, IntensityStereoFrom = 9000 }),
                (16000, 2, false, new() { BitrateKbps = 64, BitReservoir = false, ForceLongBlocks = true, WriteInfoFrame = false }),
                (44100, 1, false, new() { BitrateKbps = 200, BitReservoir = false, FreeFormat = true }),
            })
            {
                string what = $"{rate} Hz, {channels} channels, {options.BitrateKbps} kbps{(options.BitReservoir ? "" : ", no reservoir")}";
                try
                {
                    var (sound, ranges) = busy ? Mp3QuietBusy(rate, channels, rate + 5) : (Mp3FormSound(rate, channels), new() { (rate / 5, rate * 14 / 5) });
                    using var onDevice = acc.Allocate1D(sound);
                    byte[] whole = await enc.EncodeAsync(sound, channels, rate, options);
                    byte[] fromDevice = await enc.EncodeAsync(onDevice.View, channels, rate, options);
                    True(fromDevice.AsSpan().SequenceEqual(whole), $"{what}: the file of the samples on the accelerator is another");
                    int length = sound.Length / channels;
                    var (one, _) = await Mp3InPartsAsync(enc, onDevice.View, channels, rate, options, new[] { length }, 0);
                    var (few, _) = await Mp3InPartsAsync(enc, onDevice.View, channels, rate, options, new[] { length }, 3);
                    var random = new Random(rate);
                    var (many, calls) = await Mp3InPartsAsync(enc, onDevice.View, channels, rate, options,
                        Enumerable.Range(0, 1 << 20).Select(_ => random.Next(4) switch { 0 => random.Next(3), 1 => random.Next(600), _ => random.Next(7000) }), 0);
                    if (!few.AsSpan().SequenceEqual(one)) failures.Add($"{what}: with 3 frames at a time it is another file");
                    if (!many.AsSpan().SequenceEqual(one)) failures.Add($"{what}: in {calls} parts it is another file");
                    if (!options.BitReservoir)
                    {
                        if (!one.AsSpan().SequenceEqual(whole)) failures.Add($"{what}: another file than of the whole sound");
                        Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 in parts, {what}: {one.Length} bytes, as the whole; in {calls} parts too");
                        continue;
                    }
                    // the Info frame: its counts and seek table are the whole file's, and its CRC is the audio's
                    int tag = options.WriteId3 ? 10 + (one[6] << 21 | one[7] << 14 | one[8] << 7 | one[9]) : 0, info = tag + 4 + (rate >= 32000 ? channels == 1 ? 17 : 32 : channels == 1 ? 9 : 17);
                    if (one.Length != whole.Length) failures.Add($"{what}: {one.Length} bytes, the whole has {whole.Length}");
                    else if (!one.AsSpan(0, info + 152).SequenceEqual(whole.AsSpan(0, info + 152))) failures.Add($"{what}: the Info frame says something else than the whole file's");
                    int Crc(byte[] bytes)
                    {
                        int crc = 0;
                        foreach (byte b in bytes)
                        {
                            crc ^= b;
                            for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xA001 : crc >> 1;
                        }
                        return crc;
                    }
                    int opening;
                    using (var opened = await enc.OpenStreamAsync(channels, rate, options)) opening = opened.OpeningLength;
                    if ((one[info + 152] << 8 | one[info + 153]) != Crc(one[opening..])) failures.Add($"{what}: the Info frame's CRC is not the audio's");
                    // that of the frame's own first 190 bytes, with zeros where it is shorter (ffmpeg's files have it so)
                    foreach (var (file, whose) in new[] { (one, "in parts"), (whole, "whole") })
                    {
                        byte[] head = file[tag..Math.Min(opening, tag + 190)].Concat(new byte[Math.Max(0, tag + 190 - opening)]).ToArray();
                        int own = info - tag + 154;
                        if (own < 190) head[own] = head[own + 1] = 0;
                        if ((file[info + 154] << 8 | file[info + 155]) != Crc(head)) failures.Add($"{what}, {whose}: the Info frame's CRC of itself is wrong");
                    }
                    var a = await decoder.DecodeAsync(whole);
                    var b2 = await decoder.DecodeAsync(one);
                    if (b2.LostFrames != 0) failures.Add($"{what}: {b2.LostFrames} lost frames");
                    if (b2.Interleaved.Length != sound.Length) failures.Add($"{what}: decodes to {b2.Interleaved.Length} values, not {sound.Length}");
                    double before = RangeSnr(sound, a.Interleaved, channels, ranges), now = RangeSnr(sound, b2.Interleaved, channels, ranges);
                    int reaching = Mp3Sides(one).Count(s => s.MainDataBegin > 0);
                    Console.WriteLine($"[report] {acc.AcceleratorType}: MP3 in parts, {what}: {one.Length} bytes, {now:F2} dB (the whole sound's file {before:F2} dB), {reaching} frames reach back; the same in {calls} parts");
                    if (now < before - 0.3) failures.Add($"{what}: {now:F2} dB, the whole sound's file has {before:F2} dB");
                    if (reaching == 0) failures.Add($"{what}: no frame reaches back");
                    if (!OperatingSystem.IsBrowser() && FfmpegOracle.IsAvailable())
                    {
                        int shown = FfmpegOracle.DecodeFloat(one, ".mp3").Length;
                        if (shown != sound.Length) failures.Add($"{what}: ffmpeg decodes {shown} values, not {sound.Length}");
                    }
                }
                catch (Exception e) { failures.Add($"{what}: {Cause(e)}"); }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A stream says no to what it cannot do, and goes on after a part of the wrong length; one without a sound is the file of no sound; two may be open together.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Mp3EncoderStream_WrongUse_IsRefused()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new Mp3EncoderGpu(acc);
            await ThrowsAsync<NotSupportedException>(async () => await enc.OpenStreamAsync(1, 24000, new() { VbrQuality = 2 }));
            await ThrowsAsync<NotSupportedException>(async () => await enc.OpenStreamAsync(1, 24000, new() { AverageKbps = 64 }));
            await ThrowsAsync<ArgumentOutOfRangeException>(async () => await enc.OpenStreamAsync(1, 24000, new() { BitrateKbps = 320 }));
            var options = new Mp3EncodeOptions { BitrateKbps = 64, BitReservoir = false };
            float[] sound = Mp3TestTone(9000, 2, 24000, 3), other = Mp3TestTone(12000, 1, 24000, 4);
            using var stream = await enc.OpenStreamAsync(2, 24000, options);
            using var second = await enc.OpenStreamAsync(1, 24000, options);
            var (frames, more) = (new List<byte>(), new List<byte>());
            frames.AddRange(await stream.EncodeAsync(sound.AsMemory(0, 9000)));
            await ThrowsAsync<ArgumentException>(async () => await stream.EncodeAsync(sound.AsMemory(9000, 3)));
            more.AddRange(await second.EncodeAsync(other.AsMemory(0, 7000)));
            frames.AddRange(await stream.EncodeAsync(sound.AsMemory(9000)));
            more.AddRange(await second.EncodeAsync(other.AsMemory(7000)));
            frames.AddRange(await stream.FinishAsync());
            more.AddRange(await second.FinishAsync());
            await ThrowsAsync<InvalidOperationException>(async () => await stream.EncodeAsync(sound.AsMemory(0, 2)));
            await ThrowsAsync<InvalidOperationException>(async () => await stream.FinishAsync());
            True(stream.Opening!.Concat(frames).SequenceEqual(await enc.EncodeAsync(sound, 2, 24000, options)), "the file after a refused part is another");
            True(second.Opening!.Concat(more).SequenceEqual(await enc.EncodeAsync(other, 1, 24000, options)), "the file of the second stream is another");
            using var empty = await enc.OpenStreamAsync(1, 24000, options);
            var none = await empty.FinishAsync();
            True(empty.Opening!.Concat(none).SequenceEqual(await enc.EncodeAsync(ReadOnlyMemory<float>.Empty, 1, 24000, options)), "the file of no sound is another");
            empty.Dispose();
            await ThrowsAsync<ObjectDisposedException>(async () => await empty.FinishAsync());
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
