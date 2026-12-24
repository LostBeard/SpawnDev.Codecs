using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    // Floor type 0 of Vorbis, which Xiph's encoders wrote until 2001: twelve small files with every form it can have, and what
    // libvorbis plays. Written by scripts/audio/make_vorbis_floor0_fixtures.py.
    private static readonly string[] VorbisFloor0Files =
    [
        "order12_30", "order9", "order1_2", "order31_vectors", "order64", "order255", "sixteen_books", "map_of_one",
        "map_of_65535", "rate_of_one", "floors_0_and_1", "forty_bits",
    ];

    /// <summary>The samples of a fixture: byte planes of floats with 16 bits of mantissa.</summary>
    private static float[] VorbisFloor0Samples(string name)
    {
        byte[] planes = Gunzip(ReadEmbedded(TestDataPrefix + "VorbisFloor0." + name + ".f32.gz"));
        int n = planes.Length / 3;
        var samples = new float[n];
        for (int i = 0; i < n; i++)
            samples[i] = BitConverter.Int32BitsToSingle(planes[i] << 8 | planes[n + i] << 16 | planes[2 * n + i] << 24);
        return samples;
    }

    [TestMethod]
    public async Task VorbisFloor0_EveryForm_PlaysLikeLibvorbis()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var loader = new AudioLoaderGpu(acc);
            var failures = new List<string>();
            string distances = "";
            foreach (string name in VorbisFloor0Files)
            {
                float[] expected = VorbisFloor0Samples(name);
                var file = await loader.LoadAsync(ReadEmbedded(TestDataPrefix + "VorbisFloor0." + name + ".ogg"));
                if (file.Audio is not { } a) { failures.Add($"{name}: no sound"); continue; }
                if (a.Samples.Length != expected.Length) { failures.Add($"{name}: {a.Samples.Length} samples instead of {expected.Length}"); continue; }
                float peak = expected.Max(Math.Abs), worst = 0;
                for (int i = 0; i < expected.Length; i++)
                {
                    float d = Math.Abs(a.Samples[i] - expected[i]);
                    if (!(d <= worst)) worst = d;
                }
                distances += $" {name} {worst / peak:g2}";
                if (!(worst <= 1e-4f * peak)) failures.Add($"{name}: a sample differs by {worst / peak:g3} of the peak");
            }
            Console.WriteLine($"[report] largest difference, as a part of the peak:{distances}");
            Equal(0, failures.Count, string.Join("; ", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
