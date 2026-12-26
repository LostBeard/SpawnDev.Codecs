// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.

namespace SpawnDev.Codecs.Video;

/// <summary>How many chroma samples a picture has.</summary>
public enum ChromaSampling
{
    /// <summary>4:2:0: half as many as luma in both directions, what nearly all video has.</summary>
    Yuv420 = 0,
    /// <summary>4:2:2: half as many across, all of them down.</summary>
    Yuv422 = 1,
    /// <summary>4:4:0: all of them across, half as many down.</summary>
    Yuv440 = 2,
    /// <summary>4:4:4: as many as luma, for screens, text and RGB.</summary>
    Yuv444 = 3,
}

internal static class ChromaSamplingExtensions
{
    /// <summary>log2 of the luma samples across a chroma sample has.</summary>
    public static int SubsamplingX(this ChromaSampling chroma) => chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv422 ? 1 : 0;
    /// <summary>log2 of the luma samples down a chroma sample has.</summary>
    public static int SubsamplingY(this ChromaSampling chroma) => chroma is ChromaSampling.Yuv420 or ChromaSampling.Yuv440 ? 1 : 0;
    /// <summary>The format whose chroma samples have that many luma samples (log2) across and down.</summary>
    public static ChromaSampling From(int subsamplingX, int subsamplingY) => (ChromaSampling)(2 * (1 - subsamplingX) + 1 - subsamplingY);
    /// <summary>The samples of a 16x16 macroblock's three planes: 384 for 4:2:0.</summary>
    public static int MacroblockSamples(this ChromaSampling chroma) => 256 + (512 >> (chroma.SubsamplingX() + chroma.SubsamplingY()));
}
