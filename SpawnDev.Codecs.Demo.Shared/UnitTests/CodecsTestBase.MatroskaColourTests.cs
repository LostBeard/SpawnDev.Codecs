// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// MatroskaTrack's Video/Colour fields, read from two real files: ComfyUI's AV1 WebM (written by today's ComfyUI: BT.709
// matrix and primaries, sRGB transfer, broadcast range; ffprobe agrees) and an older ComfyUI VP9 WebM that carries only Range.
// VideoLoaderGpu reports the container's transfer for VP9 (its bitstream has none), as ffmpeg does for ComfyUI's color_space.

using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Category = "CpuOnly")]
    public void MatroskaTrack_Colour_ReadFromComfyUiFiles()
    {
        static MatroskaTrack Video(string resource) =>
            new MatroskaContainer(new MemoryStream(ReadEmbedded(resource), writable: false)).Tracks.First(t => t.IsVideo);

        var av1 = Video(LoadVideoAv1Prefix + "comfy_av1_webm_opus.webm");
        Equal(13UL, av1.ColourTransferCharacteristics);
        Equal(1UL, av1.ColourMatrixCoefficients);
        Equal(1UL, av1.ColourPrimaries);
        Equal(1UL, av1.ColourRange);

        var vp9 = Video("SpawnDev.Codecs.Demo.Shared.TestData.LoadVideo.vp9_with_comfyui_opus.webm");
        Equal(1UL, vp9.ColourRange);
        True(vp9.ColourTransferCharacteristics == null, $"transfer {vp9.ColourTransferCharacteristics}: the file has none");
        True(vp9.ColourMatrixCoefficients == null, $"matrix {vp9.ColourMatrixCoefficients}: the file has none");
    }
}
