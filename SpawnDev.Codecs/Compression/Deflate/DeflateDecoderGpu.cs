// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib, gzip and raw DEFLATE streams back to their data: InflateGpu's decoder (one thread, in short launches) with what is around it. The host parses the few
// bytes of the headers and trailers; the data stay on the accelerator, and so does the computing of the checksums.

using System.Runtime.Versioning;
using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Compression;

/// <summary>Settings of <see cref="DeflateDecoderGpu"/>.</summary>
public sealed record DeflateDecodeOptions
{
    /// <summary>What is around the data; null = zlib or gzip, whichever the first bytes say.</summary>
    public DeflateContainer? Container { get; init; }
    /// <summary>The dictionary the data were compressed with, if any.</summary>
    public byte[]? Dictionary { get; init; }
    /// <summary>Compare the data with the stream's checksum (and length).</summary>
    public bool VerifyChecksum { get; init; } = true;
    /// <summary>Overloads that return an array: the most bytes the data may have. A small file can stand for very many.</summary>
    public int MaxOutputBytes { get; init; } = 1 << 30;
}

/// <summary>Decompresses zlib, gzip and raw DEFLATE data.</summary>
/// <remarks>Not thread-safe: one call at a time per instance.</remarks>
public sealed class DeflateDecoderGpu : IDisposable
{
    /// <summary>What the host reads of a header at first, and at most (gzip files may have extra fields, a name and a comment).</summary>
    private const int HeaderBytes = 1024, LongestHeader = 1 << 20;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<int> _scratch, _result;
    private readonly StageBuffer<byte> _joined, _stageIn, _stageOut;
    private readonly StreamChecksumGpu _checksums;
    private Task? _load;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int, int> _init = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _step = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int> _copyBack = null!;

    // the ints the host reads back: the result, whether the decode has ended, where the stream ended, the checksum
    private const int Result = 0, Finished = 1, InputPosition = 2, Checksum = 3, ResultInts = 4;

    /// <summary>A decoder on <paramref name="accelerator"/>. Its kernels are loaded when they are first needed (<see cref="WarmUpAsync"/>).</summary>
    public DeflateDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _scratch = new(accelerator);
        _result = new(accelerator);
        _joined = new(accelerator);
        _stageIn = new(accelerator);
        _stageOut = new(accelerator);
        _checksums = new(accelerator);
    }

    /// <summary>Loads the kernels.</summary>
    public Task WarmUpAsync() => KernelLoadBatch.TogetherAsync(_accelerator, EnsureKernelsAsync,
        () => _checksums.EnsureKernelsAsync(DeflateContainer.Zlib), () => _checksums.EnsureKernelsAsync(DeflateContainer.GZip));

    private Task EnsureKernelsAsync()
    {
        var a = _accelerator;
        return KernelLoadBatch.Once(ref _load, a,
            async () => _init = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(InitKernel),
            async () => _step = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(StepKernel),
            async () => _copyBack = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int>(CopyBackKernel));
    }

    private static void InitKernel(Index1D _, ArrayView<int> scratch, ArrayView<int> result, int from, int length, int to, int capacity, int dictionary)
    {
        InflateGpu.InitRaw(from, length, to, capacity, scratch, 0);
        if (dictionary > 0) InflateGpu.SetDictionary(scratch, 0, dictionary);
        result[Finished] = 0;
    }

    private static void StepKernel(Index1D _, ArrayView<byte> data, ArrayView<byte> output, ArrayView<int> scratch, ArrayView<int> result)
    {
        InflateGpu.Step(data, output, scratch, 0, InflateGpu.StepInputBytes, InflateGpu.StepOutputBytes);
        result[Result] = InflateGpu.Result(scratch, 0);
        result[Finished] = InflateGpu.Finished(scratch, 0);
        result[InputPosition] = InflateGpu.InputPosition(scratch, 0);
    }

    // ------------------------------------------------------------------
    // Headers
    // ------------------------------------------------------------------

    /// <summary>The header of a gzip file, with its length in bytes. Throws when it is none, <see cref="InvalidDataException"/>; needs only the file's first bytes.</summary>
    public static (GZipHeader Header, int Length) ReadGZipHeader(ReadOnlySpan<byte> file)
        => TryReadGZipHeader(file, out var header, out int length) ? (header, length) : throw new InvalidDataException("The gzip header is not complete.");

    private static bool TryReadGZipHeader(ReadOnlySpan<byte> file, out GZipHeader header, out int length)
    {
        header = new GZipHeader();
        length = 0;
        if (file.Length < 10) return false;
        if (file[0] != 31 || file[1] != 139) throw new InvalidDataException("This is not a gzip file.");
        if (file[2] != 8) throw new InvalidDataException($"The gzip file has compression method {file[2]}; there is only 8, DEFLATE.");
        int flags = file[3];
        if ((flags & 0xE0) != 0) throw new InvalidDataException("The gzip header has flags that are reserved.");
        uint time = (uint)(file[4] | file[5] << 8 | file[6] << 16 | file[7] << 24);
        int at = 10;
        byte[]? extra = null;
        if ((flags & 4) != 0)
        {
            if (file.Length < at + 2) return false;
            int n = file[at] | file[at + 1] << 8;
            at += 2;
            if (file.Length < at + n) return false;
            extra = file.Slice(at, n).ToArray();
            at += n;
        }
        string? name = null, comment = null;
        for (int i = 0; i < 2; i++)
        {
            if ((flags & (8 << i)) == 0) continue;
            int n = file[at..].IndexOf((byte)0);
            if (n < 0) return false;
            string text = Encoding.Latin1.GetString(file.Slice(at, n));
            if (i == 0) name = text;
            else comment = text;
            at += n + 1;
        }
        if ((flags & 2) != 0)
        {
            if (file.Length < at + 2) return false;
            uint crc = Images.Png.PngChunkWriter.Crc32(file[..at]) & 0xFFFF;
            if (crc != (uint)(file[at] | file[at + 1] << 8)) throw new InvalidDataException("The checksum of the gzip header is wrong.");
            at += 2;
        }
        header = new GZipHeader { Text = (flags & 1) != 0, Time = time, OperatingSystem = file[9], Extra = extra, Name = name, Comment = comment, HeaderChecksum = (flags & 2) != 0 };
        length = at;
        return true;
    }

    /// <summary>The bytes before the data of a stream that begins with <paramref name="file"/>, or -1 if more of it is needed.</summary>
    private static int HeaderLength(ReadOnlySpan<byte> file, DeflateContainer container, ReadOnlySpan<byte> dictionary, bool whole)
    {
        if (container == DeflateContainer.Raw) return 0;
        if (container == DeflateContainer.GZip)
        {
            if (TryReadGZipHeader(file, out _, out int length)) return length;
            return whole ? throw new InvalidDataException("The gzip header is not complete.") : -1;
        }
        if (file.Length < 2) throw new InvalidDataException("The zlib header is not complete.");
        if ((file[0] & 15) != 8 || file[0] >> 4 > 7 || (file[0] << 8 | file[1]) % 31 != 0) throw new InvalidDataException("This is not a zlib stream.");
        if ((file[1] & 0x20) == 0) return 2;
        if (file.Length < 6) throw new InvalidDataException("The zlib header is not complete.");
        uint id = (uint)(file[2] << 24 | file[3] << 16 | file[4] << 8 | file[5]);
        if (dictionary.IsEmpty) throw new InvalidDataException($"The stream needs a preset dictionary with the Adler-32 {id:x8} (DeflateDecodeOptions.Dictionary).");
        if (DeflateEncodeOptions.Adler32(dictionary) != id) throw new InvalidDataException($"The stream needs another dictionary, one with the Adler-32 {id:x8}.");
        return 6;
    }

    // ------------------------------------------------------------------
    // The call
    // ------------------------------------------------------------------

    /// <summary>
    /// Decompresses the first <paramref name="length"/> bytes of <paramref name="data"/>, on the accelerator, into <paramref name="output"/>. Returns the bytes written; throws
    /// <see cref="InvalidDataException"/> when the stream is damaged or its data do not fit. All members of a gzip file are read.
    /// </summary>
    public async Task<int> DecodeAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, DeflateDecodeOptions? options = null)
        => await TryDecodeAsync(data, length, output, options ?? new DeflateDecodeOptions()) ?? throw new InvalidDataException($"The data have more than {output.Length} bytes, the room that is given.");

    /// <summary>As the overload, but null when the output is too small.</summary>
    private async Task<int?> TryDecodeAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, DeflateDecodeOptions o)
    {
        if (length < 0 || length > data.Length) throw new ArgumentOutOfRangeException(nameof(length));
        if (o.Container is { } known && !Enum.IsDefined(known)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown container.");
        ReadOnlyMemory<byte> whole = o.Dictionary ?? System.Array.Empty<byte>();
        await EnsureKernelsAsync();
        _scratch.Ensure(InflateGpu.ScratchInts);
        _result.Ensure(ResultInts);

        var head = await ReadAsync(data, length, 0, HeaderBytes);
        var container = o.Container ?? (head.Length >= 2 && head[0] == 31 && head[1] == 139 ? DeflateContainer.GZip : DeflateContainer.Zlib);
        if (container == DeflateContainer.GZip) whole = default;
        // matches reach into the last 32 KB of a dictionary
        var dictionary = whole.Length > 32768 ? whole[^32768..] : whole;
        int before = dictionary.Length;
        int capacity = (int)Math.Min(output.Length, int.MaxValue - (1 << 20));
        ArrayView<byte> target = output;
        if (before > 0)
        {
            _joined.Ensure((long)before + capacity);
            DeviceTransfer.Upload(_joined.View.SubView(0, before), dictionary.Span);
            target = _joined.View;
        }

        int at = 0, written = 0;
        while (true)
        {
            int header = HeaderLength(head, container, whole.Span, head.Length == length - at);
            if (header < 0)
            {
                head = await ReadAsync(data, length, at, LongestHeader);
                header = HeaderLength(head, container, whole.Span, true);
            }
            int from = at + header;
            _init(1, _scratch.View, _result.View, from, length - from, written, before + capacity - written, before);
            int[] state;
            int launches = 4;
            do
            {
                for (int i = 0; i < launches; i++)
                {
                    _step(1, data, target, _scratch.View, _result.View);
                    await _pacer.LaunchedAsync();
                }
                launches = Math.Min(2 * launches, LaunchPacer.WaitEvery);
                await _accelerator.SynchronizeAsync();
                state = await _result.View.SubView(0, ResultInts).CopyToHostAsync();
            }
            while (state[Finished] == 0);
            if (state[Result] == -(int)InflateError.OutputOverflow) return null;
            if (state[Result] < 0) throw new InvalidDataException($"The DEFLATE data are damaged: {(InflateError)(-state[Result])}.");
            int bytes = state[Result] - before;
            at = state[InputPosition];

            int trailer = container switch { DeflateContainer.Zlib => 4, DeflateContainer.GZip => 8, _ => 0 };
            head = trailer == 0 ? System.Array.Empty<byte>() : await ReadAsync(data, length, at, trailer + HeaderBytes);
            if (head.Length < trailer) throw new InvalidDataException("The stream ends before its checksum.");
            if (trailer > 0 && o.VerifyChecksum)
            {
                await _checksums.RunAsync(container, target, before + written, bytes, _result.View, Checksum);
                await _accelerator.SynchronizeAsync();
                uint sum = (uint)(await _result.View.SubView(0, ResultInts).CopyToHostAsync())[Checksum];
                uint expected = container == DeflateContainer.Zlib
                    ? (uint)(head[0] << 24 | head[1] << 16 | head[2] << 8 | head[3])
                    : (uint)(head[0] | head[1] << 8 | head[2] << 16 | head[3] << 24);
                if (sum != expected) throw new InvalidDataException("The data are not those the stream was made from: the checksum is another.");
                if (container == DeflateContainer.GZip && (uint)(head[4] | head[5] << 8 | head[6] << 16 | head[7] << 24) != (uint)bytes)
                    throw new InvalidDataException("The data are not those the file was made from: the length is another.");
            }
            written += bytes;
            at += trailer;
            head = head[trailer..];
            // a gzip file may have more members; what else follows is not part of it
            if (container != DeflateContainer.GZip || head.Length < 2 || head[0] != 31 || head[1] != 139) break;
        }
        if (before > 0 && written > 0)
        {
            _copyBack(written, _joined.View, output, before);
            await _accelerator.SynchronizeAsync();
        }
        return written;
    }

    /// <summary>A thread for each byte: what is behind the dictionary.</summary>
    private static void CopyBackKernel(Index1D i, ArrayView<byte> from, ArrayView<byte> to, int at) => to[i.X] = from[at + i.X];

    /// <summary>Up to <paramref name="count"/> bytes from <paramref name="at"/> on, for the host.</summary>
    private async Task<byte[]> ReadAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, int at, int count)
    {
        count = Math.Min(count, length - at);
        if (count <= 0) return System.Array.Empty<byte>();
        // read backs begin at a multiple of 4 bytes
        int skip = at & 3;
        var bytes = await DeviceTransfer.DownloadAsync(data.SubView(at - skip, length - at + skip), count + skip);
        return bytes[skip..];
    }

    // ------------------------------------------------------------------
    // Managed and typed arrays
    // ------------------------------------------------------------------

    /// <summary>Decodes into the stage buffer, which grows until the data fit. Returns their length.</summary>
    private async Task<int> DecodeStagedAsync(int length, long guess, DeflateDecodeOptions o)
    {
        if (o.MaxOutputBytes < 0) throw new ArgumentOutOfRangeException(nameof(o), "MaxOutputBytes must not be negative.");
        long capacity = Math.Clamp(guess, 1, Math.Max(1, o.MaxOutputBytes));
        while (true)
        {
            _stageOut.Ensure(capacity);
            int? n = await TryDecodeAsync(_stageIn.View, length, _stageOut.View.SubView(0, capacity), o);
            if (n is { } bytes)
            {
                if (bytes <= o.MaxOutputBytes) return bytes;
            }
            else if (capacity < o.MaxOutputBytes)
            {
                capacity = Math.Min(4 * capacity, o.MaxOutputBytes);
                continue;
            }
            throw new DecodeLimitException($"The data have more than the {o.MaxOutputBytes} bytes DeflateDecodeOptions.MaxOutputBytes allows.");
        }
    }

    /// <summary>A guess at the size of the data: gzip files end with it, other data are often a quarter of it.</summary>
    private static long Guess(int length, ReadOnlySpan<byte> first, ReadOnlySpan<byte> last)
    {
        long guess = 4L * length + 1024;
        if (length >= 18 && first[0] == 31 && first[1] == 139)
        {
            uint size = (uint)(last[0] | last[1] << 8 | last[2] << 16 | last[3] << 24);
            // no more than DEFLATE can make of so many bytes
            if (size > 0 && size <= 1032L * length) guess = size;
        }
        return guess;
    }

    /// <summary>Decompresses managed bytes.</summary>
    public async Task<byte[]> DecodeAsync(ReadOnlyMemory<byte> data, DeflateDecodeOptions? options = null)
    {
        _stageIn.Ensure(Math.Max(4, data.Length));
        if (data.Length > 0) DeviceTransfer.Upload(_stageIn.View.SubView(0, data.Length), data.Span);
        long guess = data.Length < 4 ? 1024 : Guess(data.Length, data.Span, data.Span[^4..]);
        int n = await DecodeStagedAsync(data.Length, guess, options ?? new DeflateDecodeOptions());
        return n == 0 ? System.Array.Empty<byte>() : await DeviceTransfer.DownloadAsync(_stageOut.View, n);
    }

    /// <summary>Decompresses a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> DecodeAsync(TypedArray data, DeflateDecodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        int length = checked((int)data.ByteLength);
        _stageIn.Ensure(Math.Max(4, length));
        if (length > 0) DeviceTransfer.Upload(_stageIn.View, data);
        int n = await DecodeStagedAsync(length, 4L * length + 1024, options ?? new DeflateDecodeOptions());
        return n == 0 ? new Uint8Array(0) : await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, n);
    }

    /// <summary>Releases the buffers.</summary>
    public void Dispose()
    {
        _scratch.Dispose();
        _result.Dispose();
        _joined.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _checksums.Dispose();
    }
}
