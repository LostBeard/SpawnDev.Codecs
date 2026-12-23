// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The VP8 encoder's motion vector coding (Vp8MvWriter) against the decoder's own reader (Vp8FullModeKernel.ReadMvComponent):
// every component value -1023 .. 1023 (short and long forms, the implicit bit 3, the sign), row and column probabilities
// random, written by one GPU thread with the boolean encoder and read back by the decoder's bool decoder in the same kernel.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>Thread 0: values[k] written with the probabilities of component k % 2, the stream stopped, then read back to decoded[k].</summary>
    private static void Vp8MvWriterRoundTripKernel(Index1D i, ArrayView<int> values, ArrayView<byte> probs, ArrayView<short> list, ArrayView<byte> stream, ArrayView<int> decoded, int count)
    {
        if (i != 0) return;
        var bw = Vp8BoolEncoderGpu.Init();
        long decisions = 0;
        for (int k = 0; k < count; k++) Vp8MvWriter.WriteComponent(list, ref decisions, (k & 1) * Vp8FullContext.MvComponent, values[k]);
        for (long k = 0; k < decisions; k++) Vp8BoolEncoderGpu.EncodeBool(ref bw, stream, list[k] & 1, probs[(list[k] >> 1) - Vp8DecisionList.Adaptive]);
        Vp8BoolEncoderGpu.Stop(ref bw, stream);
        var bd = Vp8BdOps.Init(stream, 0, (int)bw.OutLen);
        for (int k = 0; k < count; k++) decoded[k] = Vp8FullModeKernel.ReadMvComponent(ref bd, stream, probs, (k & 1) * Vp8FullContext.MvComponent);
        decoded[count] = bd.Err;
    }

    [TestMethod(Timeout = 600000)]
    public async Task Vp8MvWriter_EveryComponent_DecoderReadsItBack()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            RequireFeatures(acc, SerialStreamKernels);
            var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<short>, ArrayView<byte>, ArrayView<int>, int>(Vp8MvWriterRoundTripKernel);
            var rng = new Random(11);
            var values = Enumerable.Range(-1023, 2047).ToList();
            values.AddRange(Enumerable.Range(0, 1000).Select(_ => rng.Next(-1023, 1024)));   // and a random order of them
            var probs = new byte[2 * Vp8FullContext.MvComponent];
            for (int k = 0; k < probs.Length; k++) probs[k] = (byte)rng.Next(1, 256);
            using var dValues = acc.Allocate1D(values.ToArray());
            using var dProbs = acc.Allocate1D(probs);
            using var dList = acc.Allocate1D<short>(values.Count * 12);   // a component is at most 12 decisions
            using var dStream = acc.Allocate1D<byte>(values.Count * 4 + 64);
            using var dDecoded = acc.Allocate1D<int>(values.Count + 1);
            kernel(1, dValues.View, dProbs.View, dList.View, dStream.View, dDecoded.View, values.Count);
            var decoded = await dDecoded.CopyToHostAsync();
            int wrong = 0;
            string first = "";
            for (int k = 0; k < values.Count; k++)
                if (decoded[k] != values[k]) { if (wrong++ == 0) first = $"value {k}: wrote {values[k]}, read {decoded[k]}"; }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {values.Count} motion vector components written and read back, {wrong} differ");
            True(decoded[values.Count] == 0, "the decoder ran past the end of the stream");
            True(wrong == 0, $"{wrong} of {values.Count} components read back differently; first: {first}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}
