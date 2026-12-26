// Test-side: old contents in the memory a codec keeps between calls. An accelerator hands out memory as the last user left it (CUDA, OpenCL, the CPU), so
// a kernel that reads a value nobody wrote works for as long as that memory happens to hold zeros. A test runs a codec once, fills its buffers, and runs it
// again: the output must stay the same.
//
// The fill is a small number (3), not rubbish: where such a value is a loop count or an index, rubbish can hang the device or write anywhere; 3 only gives a
// wrong output.

using System.Reflection;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

/// <summary>Fills the accelerator buffers an object keeps, for tests of codecs that must not depend on what those held before.</summary>
internal static class WorkingMemory
{
    /// <summary>
    /// Sets every element of every accelerator buffer in the fields of <paramref name="owner"/> and of the SpawnDev.Codecs objects it holds to
    /// <paramref name="value"/>, except the fields named in <paramref name="keep"/> (tables written once, by the constructor). Returns the names of the buffers.
    /// </summary>
    public static async Task<List<string>> FillAsync(Accelerator acc, object owner, int value, params string[] keep)
    {
        var filled = new List<string>();
        Visit(owner, owner.GetType().Name, new HashSet<object>(ReferenceEqualityComparer.Instance), filled, value, keep);
        await acc.SynchronizeAsync();
        return filled;
    }

    /// <summary>Every buffer <see cref="FillAsync"/> would fill, by name.</summary>
    public static List<(string Name, MemoryBuffer Buffer)> Buffers(object owner, params string[] keep)
    {
        var found = new List<(string, MemoryBuffer)>();
        Visit(owner, owner.GetType().Name, new HashSet<object>(ReferenceEqualityComparer.Instance), new List<string>(), 0, keep, found);
        return found;
    }

    /// <summary>Fills one buffer.</summary>
    public static void FillOne(MemoryBuffer buffer, int value, string name) => Fill(buffer, value, name);

    private static void Visit(object o, string path, HashSet<object> seen, List<string> filled, int value, string[] keep, List<(string, MemoryBuffer)>? list = null)
    {
        if (!seen.Add(o)) return;
        for (Type? type = o.GetType(); type != null && type != typeof(object); type = type.BaseType)
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (field.FieldType.IsPrimitive || keep.Contains(field.Name)) continue;
                object? held = field.GetValue(o);
                string name = $"{path}.{field.Name}";
                if (held is System.Array { Rank: 1 } many && !many.GetType().GetElementType()!.IsPrimitive)
                    for (int i = 0; i < many.Length; i++) Take(many.GetValue(i), $"{name}[{i}]");
                else Take(held, name);
            }

        void Take(object? held, string name)
        {
            if (held is MemoryBuffer buffer)
            {
                if (!seen.Add(buffer)) return;
                if (list != null) { if (buffer.Length > 0) list.Add((name, buffer)); }
                else if (Fill(buffer, value, name)) filled.Add(name);
            }
            else if (held != null && held is not Delegate && held.GetType() is { IsClass: true } type && type.Namespace?.StartsWith("SpawnDev.Codecs", StringComparison.Ordinal) == true)
                Visit(held, name, seen, filled, value, keep, list);
        }
    }

    private static bool Fill(MemoryBuffer buffer, int value, string name)
    {
        if (buffer.Length == 0) return false;
        switch (buffer)
        {
            case MemoryBuffer1D<byte, Stride1D.Dense> b: Fill(b.View, (byte)value); break;
            case MemoryBuffer1D<sbyte, Stride1D.Dense> b: Fill(b.View, (sbyte)value); break;
            case MemoryBuffer1D<short, Stride1D.Dense> b: Fill(b.View, (short)value); break;
            case MemoryBuffer1D<ushort, Stride1D.Dense> b: Fill(b.View, (ushort)value); break;
            case MemoryBuffer1D<int, Stride1D.Dense> b: Fill(b.View, value); break;
            case MemoryBuffer1D<uint, Stride1D.Dense> b: Fill(b.View, (uint)value); break;
            case MemoryBuffer1D<long, Stride1D.Dense> b: Fill(b.View, (long)value); break;
            case MemoryBuffer1D<ulong, Stride1D.Dense> b: Fill(b.View, (ulong)value); break;
            case MemoryBuffer1D<float, Stride1D.Dense> b: Fill(b.View, (float)value); break;
            case MemoryBuffer1D<double, Stride1D.Dense> b: Fill(b.View, (double)value); break;
            default: throw new NotSupportedException($"WorkingMemory: {name} is a {buffer.GetType()}: add its element type.");
        }
        return true;
    }

    private static void Fill<T>(ArrayView1D<T, Stride1D.Dense> view, T value) where T : unmanaged
    {
        var piece = new T[(int)Math.Min(view.Length, 1 << 20)];
        System.Array.Fill(piece, value);
        for (long at = 0; at < view.Length; at += piece.Length)
        {
            int n = (int)Math.Min(piece.Length, view.Length - at);
            view.SubView(at, n).CopyFromCPU(n == piece.Length ? piece : piece[..n]);
        }
    }
}
