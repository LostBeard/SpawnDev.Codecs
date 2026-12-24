using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using ILGPU.Runtime.CPU;
using SpawnDev.Codecs.Images.Texture;

namespace SpawnDev.Codecs.DemoConsole;

/// <summary>
/// Encodes a raw RGBA8 picture (BC6H: RGBA16F) to BCn blocks with <see cref="BcnEncoderGpu"/> and times it (the texture encode speed
/// bench; compare the blocks with the reference encoder's for the same picture).
///
/// Run: SpawnDev.Codecs.DemoConsole bcn-encode in.rgba width height bc1|bc1a|bc2|bc3|bc4|bc4s|bc5|bc5s|bc6hu|bc6hs|bc7 out [cpu|cuda|opencl=cpu] [time] [o1|o2]
/// (o1 / o2: force that OptimizationLevel; otherwise ILGPU's default, O2 since 5.4.9.)
/// </summary>
internal static class BcnEncode
{
    public static async Task<int> Run(string[] args)
    {
        if (args.Length < 6)
        {
            Console.WriteLine("usage: bcn-encode <in.rgba> <width> <height> <bc1|bc1a|bc2|bc3|bc4|bc4s|bc5|bc5s|bc6hu|bc6hs|bc7> <out> [cpu|cuda|opencl] [time] [o1|o2]");
            return 2;
        }
        byte[] rgba = File.ReadAllBytes(args[1]);
        int width = int.Parse(args[2]), height = int.Parse(args[3]);
        var format = args[4] switch
        {
            "bc1" => BcnFormat.Bc1,
            "bc1a" => BcnFormat.Bc1Alpha,
            "bc2" => BcnFormat.Bc2,
            "bc3" => BcnFormat.Bc3,
            "bc4" => BcnFormat.Bc4,
            "bc4s" => BcnFormat.Bc4Signed,
            "bc5" => BcnFormat.Bc5,
            "bc5s" => BcnFormat.Bc5Signed,
            "bc6hu" => BcnFormat.Bc6hUnsigned,
            "bc6hs" => BcnFormat.Bc6hSigned,
            "bc7" => BcnFormat.Bc7,
            _ => throw new ArgumentException($"unknown format {args[4]}"),
        };
        string backend = args.Length > 6 ? args[6] : "cpu";
        OptimizationLevel? level = args.Length > 8 ? (args[8] == "o2" ? OptimizationLevel.O2 : OptimizationLevel.O1) : null;
        using var ctx = backend switch
        {
            "cuda" => Context.Create(b => { b.Cuda(); if (level is { } l) b.Optimize(l); }),
            "opencl" => Context.Create(b => { b.OpenCL(); if (level is { } l) b.Optimize(l); }),
            _ => Context.Create(b => { b.CPU(); if (level is { } l) b.Optimize(l); }),
        };
        using Accelerator acc = backend switch
        {
            "cuda" => ctx.CreateCudaAccelerator(0),
            "opencl" => ctx.CreateCLAccelerator(0),
            _ => ctx.CreateCPUAccelerator(0),
        };
        using var enc = new BcnEncoderGpu(acc);
        bool half = format is BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned;
        byte[] blocks = half ? await enc.EncodeHalfAsync(rgba, width, height, format) : await enc.EncodeAsync(rgba, width, height, format);
        File.WriteAllBytes(args[5], blocks);
        Console.WriteLine($"{width}x{height} -> {blocks.Length} bytes {format} ({acc.AcceleratorType}, {(level is { } lv ? lv.ToString() : "default " + ctx.Properties.OptimizationLevel)})");
        if (args.Length > 7 && args[7] == "time")
        {
            // Warm (kernels compiled above): best of 3, device to device.
            using var dIn = acc.Allocate1D<byte>(half ? 1 : rgba.Length);
            if (!half) dIn.View.CopyFromCPU(rgba);
            using var dHalf = acc.Allocate1D<uint>(half ? rgba.Length / 4 : 1);
            if (half) dHalf.View.CopyFromCPU(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(rgba).ToArray());
            using var dOut = acc.Allocate1D<byte>(blocks.Length);
            double best = double.MaxValue;
            for (int r = 0; r < 3; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                if (half) enc.EncodeHalf(dHalf.View, width, height, format, dOut.View);
                else enc.Encode(dIn.View, width, height, format, dOut.View);
                await acc.SynchronizeAsync();
                best = Math.Min(best, sw.Elapsed.TotalSeconds);
            }
            double mpix = (double)width * height / 1e6;
            Console.WriteLine($"encode best {best:F4} s = {mpix / best:F1} Mpixel/s");
        }
        return 0;
    }
}
