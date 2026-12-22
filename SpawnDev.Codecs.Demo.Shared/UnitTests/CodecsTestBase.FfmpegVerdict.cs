// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// What a [report] line says about ffmpeg for one case of a test: "agrees" only when ffmpeg ran and none of its checks failed for
    /// the case (<see cref="FfmpegFailed"/>), "DIFFERS" when one did, "not here" where it cannot run (browsers). The lines used to say
    /// "agrees" whenever ffmpeg was installed, also in a run whose ffmpeg checks failed (seen in a red-check, 2026-12-22).
    /// </summary>
    private static string FfmpegVerdict(List<string> failures, string caseName)
        => !FfmpegOracle.IsAvailable() ? "not here" : FfmpegFailed(failures, caseName) ? "DIFFERS" : "agrees";

    /// <summary>
    /// True if one of <paramref name="failures"/> is an ffmpeg check of the case: it starts with <paramref name="caseName"/> as a whole
    /// ("352x288 q6" is not the case of "352x288 q60: ...") and names ffmpeg. "" is every case, for a test that has only one.
    /// </summary>
    private static bool FfmpegFailed(List<string> failures, string caseName)
    {
        foreach (string f in failures)
            if (f.StartsWith(caseName, StringComparison.Ordinal) && f.Contains("ffmpeg", StringComparison.Ordinal)
                && (caseName.Length == 0 || f.Length == caseName.Length || !char.IsLetterOrDigit(f[caseName.Length])))
                return true;
        return false;
    }

    [TestMethod]
    public Task FfmpegVerdict_LooksAtTheCasesOwnFailures()
    {
        const string name = "352x288 q60";
        // the texts the AV1 and VP8 tests write: something different after the case's name each time
        foreach (string failure in new[]
        {
            $"{name}: ffmpeg decoded 2 of 3 frames", $"{name}, frame 1: ffmpeg differs from the encoder's reconstruction",
            $"{name}, B_PRED on: ffmpeg differs from the encoder's reconstruction", $"{name} frame 1: ffmpeg's picture differs from ours",
            $"{name} mode 2, frame 0: ffmpeg differs from the encoder's reconstruction",
        })
        {
            var failures = new List<string> { "17x33 q20: something else", failure };
            True(FfmpegFailed(failures, name), $"not seen: {failure}");
            True(FfmpegFailed(failures, ""), $"not seen without a case name: {failure}");
            True(!FfmpegFailed(failures, "352x288 q6"), $"\"352x288 q6\" took the failure of another case: {failure}");
            True(!FfmpegFailed(failures, "834x470 q60"), $"\"834x470 q60\" took the failure of another case: {failure}");
        }
        True(!FfmpegFailed(new List<string>(), name), "no failures");
        True(!FfmpegFailed(new List<string> { $"{name}, frame 1: decodes to another picture than the encoder's reconstruction" }, name), "our decoder's failure is not ffmpeg's");
        Equal(FfmpegOracle.IsAvailable() ? "agrees" : "not here", FfmpegVerdict(new List<string>(), name), "no failures");
        Equal(FfmpegOracle.IsAvailable() ? "DIFFERS" : "not here", FfmpegVerdict(new List<string> { $"{name}: ffmpeg decoded 2 of 3 frames" }, name), "an ffmpeg failure");
        return Task.CompletedTask;
    }
}
