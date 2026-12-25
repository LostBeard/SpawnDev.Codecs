// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// MD5 (RFC 1321) of FLAC samples on the accelerator: the digest STREAMINFO carries, over every sample's little-endian
// bytes (ceil(bits / 8) per sample, interleaved).
//
// Each block's digest starts from the last one's, so one thread has to walk them all, and what that thread does decides how
// long a file takes. So everything that can be done beside it is: WordsKernel (one thread per word) gathers the samples' bytes into the
// padded message, and ChainKernel (one thread) only loads a block's 16 words and computes, its 64 steps written out with their
// constants. (One kernel did both until 2026-12-23: four bytes a step, a 64-bit division each, and the constants from a table: 284 us
// a block on a Radeon RX 590.) Bounded launches: BlocksPerLaunch blocks each, the state in md5[0..4) between them. And few of them in
// flight: Windows resets a card that works for two seconds on what was submitted together, and the CUDA driver submits launches that
// nothing waits for together. A sound of 30 s did that on a GeForce 940MX with Codecs 1.1.21, whose launches were short enough each.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Audio.Flac;

/// <summary>MD5 of FLAC sample bytes (see the file header): its kernels, and the launch loop the encoder and the decoder share.</summary>
internal sealed class FlacMd5Gpu
{
    /// <summary>The md5 view: state words at [0..4), digest bytes, one an element, at [Digest..Digest + 16).</summary>
    public const int Digest = 4, Size = 20;

    /// <summary>Blocks per launch: a multiple of 3, so that a launch starts at a whole sample whatever the bytes of one (1 to 4).</summary>
    public const int BlocksPerLaunch = 3 * 1024;

    /// <summary>Launches, two for each <see cref="BlocksPerLaunch"/> blocks, before the next one waits for the accelerator to finish.</summary>
    private const int LaunchesInFlight = 8;

    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<int>, ArrayView<uint>, int, long, int, int, long> _words = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<uint>, int> _chain = null!;

    private FlacMd5Gpu(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Loads the kernels (awaited loads: each compile yields to the browser's event loop first).</summary>
    public static async Task<FlacMd5Gpu> CreateAsync(Accelerator a)
    {
        var md5 = new FlacMd5Gpu(a);
        await KernelLoadBatch.TogetherAsync(a,
            async () => md5._words = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<uint>, int, long, int, int, long>(WordsKernel),
            async () => md5._chain = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<uint>, int>(ChainKernel));
        return md5;
    }

    /// <summary>
    /// The digest of the first <paramref name="totalBytes"/> bytes of <paramref name="input"/>'s samples (interleaved, <paramref name="bytesPerSample"/>
    /// bytes each) to <paramref name="md5"/> (<see cref="Size"/> elements). It is there when the task ends.
    /// </summary>
    public async Task RunAsync(ArrayView1D<int, Stride1D.Dense> input, ArrayView1D<uint, Stride1D.Dense> md5, int bytesPerSample, long totalBytes)
    {
        var pacer = new LaunchPacer(_accelerator, LaunchesInFlight, LaunchesInFlight);
        md5.SubView(0, 4).CopyFromCPU(new uint[] { 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476 });
        long blocks = (totalBytes + 8) / 64 + 1;   // with the 0x80 and the 8 bytes of length
        using var words = _accelerator.Allocate1D<uint>(Math.Min(blocks, BlocksPerLaunch) * 16);
        for (long first = 0; first < blocks; first += BlocksPerLaunch)
        {
            int count = (int)Math.Min(BlocksPerLaunch, blocks - first);
            // negative when the data ended in the launch before and only the length is left: that launch has the 0x80 already
            int data = (int)Math.Min(totalBytes - first * 64, count * 64L);
            _words(new Index1D(count * 16), input, words.View, bytesPerSample, first * 64 / bytesPerSample, data, first + count == blocks ? count * 16 - 2 : -1, totalBytes * 8);
            await pacer.LaunchedAsync();
            _chain(new Index1D(1), words.View, md5, count);
            await pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();   // before the words go
    }

    /// <summary>
    /// Thread = a word of a launch's blocks: 4 bytes of the samples from <paramref name="firstSample"/> on, of which <paramref name="data"/> bytes are left (at
    /// most the blocks'), then 0x80 and zeros; the message's length in bits is the two words at <paramref name="lengthAt"/> (-1: not in these blocks).
    /// </summary>
    public static void WordsKernel(Index1D i, ArrayView<int> input, ArrayView<uint> words, int bytesPerSample, long firstSample, int data, int lengthAt, long lengthBits)
    {
        int index = i;
        uint word = 0;
        if (lengthAt >= 0 & index >= lengthAt) word = index == lengthAt ? (uint)(lengthBits & 0xFFFFFFFFL) : (uint)(lengthBits >> 32);
        else
            for (int k = 0; k < 4; k++)
            {
                int at = index * 4 + k;
                uint b = at == data ? 0x80u : 0u;
                if (at < data)
                {
                    int sample = at / bytesPerSample;
                    b = (uint)(input[firstSample + sample] >> (8 * (at - sample * bytesPerSample))) & 0xFF;
                }
                word |= b << (8 * k);
            }
        words[index] = word;
    }

    private static uint Rotl(uint x, int c) => (x << c) | (x >> (32 - c));
    private static uint F(uint a, uint b, uint c, uint d, uint m, int s, uint t) => b + Rotl(a + ((b & c) | (~b & d)) + m + t, s);
    private static uint G(uint a, uint b, uint c, uint d, uint m, int s, uint t) => b + Rotl(a + ((d & b) | (~d & c)) + m + t, s);
    private static uint H(uint a, uint b, uint c, uint d, uint m, int s, uint t) => b + Rotl(a + (b ^ c ^ d) + m + t, s);
    private static uint I(uint a, uint b, uint c, uint d, uint m, int s, uint t) => b + Rotl(a + (c ^ (b | ~d)) + m + t, s);

    /// <summary>One thread: <paramref name="count"/> blocks of <paramref name="words"/>, from the state in <paramref name="md5"/>; the state and its bytes back.</summary>
    public static void ChainKernel(Index1D _, ArrayView<uint> words, ArrayView<uint> md5, int count)
    {
        uint a0 = md5[0], b0 = md5[1], c0 = md5[2], d0 = md5[3];
        for (int block = 0; block < count; block++)
        {
            int at = block * 16;
            uint m0 = words[at + 0], m1 = words[at + 1], m2 = words[at + 2], m3 = words[at + 3];
            uint m4 = words[at + 4], m5 = words[at + 5], m6 = words[at + 6], m7 = words[at + 7];
            uint m8 = words[at + 8], m9 = words[at + 9], m10 = words[at + 10], m11 = words[at + 11];
            uint m12 = words[at + 12], m13 = words[at + 13], m14 = words[at + 14], m15 = words[at + 15];
            uint a = a0, b = b0, c = c0, d = d0;
            a = F(a, b, c, d, m0, 7, 0xd76aa478); d = F(d, a, b, c, m1, 12, 0xe8c7b756);
            c = F(c, d, a, b, m2, 17, 0x242070db); b = F(b, c, d, a, m3, 22, 0xc1bdceee);
            a = F(a, b, c, d, m4, 7, 0xf57c0faf); d = F(d, a, b, c, m5, 12, 0x4787c62a);
            c = F(c, d, a, b, m6, 17, 0xa8304613); b = F(b, c, d, a, m7, 22, 0xfd469501);
            a = F(a, b, c, d, m8, 7, 0x698098d8); d = F(d, a, b, c, m9, 12, 0x8b44f7af);
            c = F(c, d, a, b, m10, 17, 0xffff5bb1); b = F(b, c, d, a, m11, 22, 0x895cd7be);
            a = F(a, b, c, d, m12, 7, 0x6b901122); d = F(d, a, b, c, m13, 12, 0xfd987193);
            c = F(c, d, a, b, m14, 17, 0xa679438e); b = F(b, c, d, a, m15, 22, 0x49b40821);
            a = G(a, b, c, d, m1, 5, 0xf61e2562); d = G(d, a, b, c, m6, 9, 0xc040b340);
            c = G(c, d, a, b, m11, 14, 0x265e5a51); b = G(b, c, d, a, m0, 20, 0xe9b6c7aa);
            a = G(a, b, c, d, m5, 5, 0xd62f105d); d = G(d, a, b, c, m10, 9, 0x02441453);
            c = G(c, d, a, b, m15, 14, 0xd8a1e681); b = G(b, c, d, a, m4, 20, 0xe7d3fbc8);
            a = G(a, b, c, d, m9, 5, 0x21e1cde6); d = G(d, a, b, c, m14, 9, 0xc33707d6);
            c = G(c, d, a, b, m3, 14, 0xf4d50d87); b = G(b, c, d, a, m8, 20, 0x455a14ed);
            a = G(a, b, c, d, m13, 5, 0xa9e3e905); d = G(d, a, b, c, m2, 9, 0xfcefa3f8);
            c = G(c, d, a, b, m7, 14, 0x676f02d9); b = G(b, c, d, a, m12, 20, 0x8d2a4c8a);
            a = H(a, b, c, d, m5, 4, 0xfffa3942); d = H(d, a, b, c, m8, 11, 0x8771f681);
            c = H(c, d, a, b, m11, 16, 0x6d9d6122); b = H(b, c, d, a, m14, 23, 0xfde5380c);
            a = H(a, b, c, d, m1, 4, 0xa4beea44); d = H(d, a, b, c, m4, 11, 0x4bdecfa9);
            c = H(c, d, a, b, m7, 16, 0xf6bb4b60); b = H(b, c, d, a, m10, 23, 0xbebfbc70);
            a = H(a, b, c, d, m13, 4, 0x289b7ec6); d = H(d, a, b, c, m0, 11, 0xeaa127fa);
            c = H(c, d, a, b, m3, 16, 0xd4ef3085); b = H(b, c, d, a, m6, 23, 0x04881d05);
            a = H(a, b, c, d, m9, 4, 0xd9d4d039); d = H(d, a, b, c, m12, 11, 0xe6db99e5);
            c = H(c, d, a, b, m15, 16, 0x1fa27cf8); b = H(b, c, d, a, m2, 23, 0xc4ac5665);
            a = I(a, b, c, d, m0, 6, 0xf4292244); d = I(d, a, b, c, m7, 10, 0x432aff97);
            c = I(c, d, a, b, m14, 15, 0xab9423a7); b = I(b, c, d, a, m5, 21, 0xfc93a039);
            a = I(a, b, c, d, m12, 6, 0x655b59c3); d = I(d, a, b, c, m3, 10, 0x8f0ccc92);
            c = I(c, d, a, b, m10, 15, 0xffeff47d); b = I(b, c, d, a, m1, 21, 0x85845dd1);
            a = I(a, b, c, d, m8, 6, 0x6fa87e4f); d = I(d, a, b, c, m15, 10, 0xfe2ce6e0);
            c = I(c, d, a, b, m6, 15, 0xa3014314); b = I(b, c, d, a, m13, 21, 0x4e0811a1);
            a = I(a, b, c, d, m4, 6, 0xf7537e82); d = I(d, a, b, c, m11, 10, 0xbd3af235);
            c = I(c, d, a, b, m2, 15, 0x2ad7d2bb); b = I(b, c, d, a, m9, 21, 0xeb86d391);
            a0 += a; b0 += b; c0 += c; d0 += d;
        }
        md5[0] = a0; md5[1] = b0; md5[2] = c0; md5[3] = d0;
        for (int i = 0; i < 16; i++)
        {
            uint w = i < 4 ? a0 : i < 8 ? b0 : i < 12 ? c0 : d0;
            md5[Digest + i] = (w >> (8 * (i & 3))) & 0xFF;
        }
    }
}
