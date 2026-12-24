using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

/// <summary>
/// End-to-end test of <see cref="VorbisSetupHeaderParser"/>. Builds a full
/// minimal setup packet byte stream from all the sub-component writers used
/// in the prior slices and verifies every section parses correctly.
/// </summary>
public abstract partial class CodecsTestBase
{
    private static byte[] BuildMinimalSetupPacket(int audioChannels)
    {
        // Header: 1 byte packet-type 0x05 + 6 bytes "vorbis"
        var prefix = new byte[] { 0x05, (byte)'v', (byte)'o', (byte)'r', (byte)'b', (byte)'i', (byte)'s' };
        var w = new VorbisTestWriter();

        // ---- 1 codebook: minimal 2-entry all-length-1, no lookup ----
        w.Write(0, 8);                 // codebook_count - 1 = 0 -> 1
        // codebook #0
        w.Write(0x564342, 24);         // sync
        w.Write(1, 16);                // dimensions
        w.Write(2, 24);                // entries
        w.Write(0, 1);                 // ordered = no
        w.Write(0, 1);                 // sparse = no
        w.Write(0, 5); w.Write(0, 5);  // lengths 1 and 1 (writing 0 means length-1=0)
        w.Write(0, 4);                 // lookup_type = 0

        // ---- 1 time entry, value 0 ----
        w.Write(0, 6);                 // time_count - 1 = 0 -> 1
        w.Write(0, 16);                // placeholder

        // ---- 1 floor 1 config, minimal ----
        w.Write(0, 6);                 // floor_count - 1 = 0 -> 1
        w.Write(1, 16);                // floor_type = 1
        w.Write(1, 5);                 // partitions
        w.Write(0, 4);                 // partition_class_list[0]
        w.Write(0, 3);                 // class 0 dimensions - 1 = 0 -> 1
        w.Write(0, 2);                 // class 0 subclasses = 0
        w.Write(1, 8);                 // subclass book 0 = 0 (written as 0+1)
        w.Write(0, 2);                 // multiplier - 1 = 0 -> 1
        w.Write(4, 4);                 // rangebits = 4
        w.Write(7, 4);                 // xlist[2] = 7

        // ---- 1 residue, type 0, minimal ----
        w.Write(0, 6);                 // residue_count - 1 = 0 -> 1
        w.Write(0, 16);                // residue_type = 0
        w.Write(0, 24); w.Write(128, 24); w.Write(31, 24); // begin/end/partition_size-1
        w.Write(0, 6);                 // 1 classification
        w.Write(0, 8);                 // classbook
        w.Write(1, 3); w.Write(0, 1);  // cascade = 0b001
        w.Write(0, 8);                 // books[0][0]

        // ---- 1 mapping type 0, mono, single submap ----
        w.Write(0, 6);                 // mapping_count - 1 = 0 -> 1
        w.Write(0, 16);                // mapping_type = 0
        w.Write(0, 1);                 // submaps flag = no
        w.Write(0, 1);                 // coupling flag = no
        w.Write(0, 2);                 // reserved
        w.Write(0, 8); w.Write(0, 8); w.Write(0, 8); // submap 0: reserved/floor/residue

        // ---- 1 mode ----
        w.Write(0, 6);                 // mode_count - 1 = 0 -> 1
        w.Write(0, 1);                 // blockflag = short
        w.Write(0, 16); w.Write(0, 16); // window + transform
        w.Write(0, 8);                 // mapping index
        w.Write(1, 1);                 // framing flag

        byte[] body = w.ToArray();
        var full = new byte[prefix.Length + body.Length];
        Array.Copy(prefix, full, prefix.Length);
        Array.Copy(body, 0, full, prefix.Length, body.Length);
        return full;
    }

    [TestMethod(Category = "CpuOnly")]
    public void VorbisSetupHeader_Minimal_ParsesEverySection()
    {
        CpuOnlyTest();
        byte[] data = BuildMinimalSetupPacket(audioChannels: 1);
        var setup = VorbisSetupHeaderParser.Parse(data, audioChannels: 1);
        Equal(1, setup.Codebooks.Length);
        Equal(2, setup.Codebooks[0].Entries);
        Equal(1, setup.Floors.Length);
        Equal(1, ((VorbisFloor1Config)setup.Floors[0]).Partitions);
        Equal(1, setup.Residues.Length);
        Equal(VorbisResidueType.Type0, setup.Residues[0].Type);
        Equal(1, setup.Mappings.Length);
        Equal(1, setup.Mappings[0].Submaps);
        Equal(1, setup.Modes.Length);
        False(setup.Modes[0].BlockFlag);
    }

    [TestMethod(Category = "CpuOnly")]
    public void VorbisSetupHeader_BadPacketType_Throws()
    {
        CpuOnlyTest();
        byte[] data = BuildMinimalSetupPacket(1);
        data[0] = 0x04;
        bool threw = false;
        try { VorbisSetupHeaderParser.Parse(data, 1); } catch (InvalidDataException) { threw = true; }
        True(threw);
    }

    [TestMethod(Category = "CpuOnly")]
    public void VorbisSetupHeader_BadMagic_Throws()
    {
        CpuOnlyTest();
        byte[] data = BuildMinimalSetupPacket(1);
        data[2] = (byte)'X';
        bool threw = false;
        try { VorbisSetupHeaderParser.Parse(data, 1); } catch (InvalidDataException) { threw = true; }
        True(threw);
    }

    [TestMethod(Category = "CpuOnly")]
    public void VorbisSetupHeader_FloorType0_IsReadAndWritten()
    {
        CpuOnlyTest();
        // The fixtures' setup headers: read, written again, the same bytes (coupled channels, two submaps and both types of floors
        // are among them). Then the values that no floor of type 0 can have.
        VorbisSetupHeader setup = null!;
        foreach (string name in VorbisFloor0Files.Reverse())
        {
            var pages = SpawnDev.Codecs.Container.Ogg.OggPageReader.EnumeratePages(ReadEmbedded(TestDataPrefix + "VorbisFloor0." + name + ".ogg"));
            var packets = SpawnDev.Codecs.Container.Ogg.OggPacketReader.AssemblePackets(pages).Take(3).Select(p => p.Data.ToArray()).ToArray();
            setup = VorbisSetupHeaderParser.Parse(packets[2], VorbisIdentificationHeaderParser.Parse(packets[0]).AudioChannels);
            EqualBytes(packets[2], VorbisHeaderPackBuilder.BuildSetupPacketBytes(setup));
        }
        // (the last one: order12_30)
        Equal(2, setup.Floors.Length);
        var a = (VorbisFloor0Config)setup.Floors[0];
        var b = (VorbisFloor0Config)setup.Floors[1];
        Equal("12 44100 64 10 130 [4, 5]", $"{a.Order} {a.Rate} {a.BarkMapSize} {a.AmplitudeBits} {a.AmplitudeDecibels} [{string.Join(", ", a.Books)}]");
        Equal("30 44100 256 12 150 [6, 7]", $"{b.Order} {b.Rate} {b.BarkMapSize} {b.AmplitudeBits} {b.AmplitudeDecibels} [{string.Join(", ", b.Books)}]");

        void Refused(VorbisFloor0Config floor)
        {
            byte[] wrong = VorbisHeaderPackBuilder.BuildSetupPacketBytes(new VorbisSetupHeader
            {
                Codebooks = setup.Codebooks, Floors = [floor, b], Residues = setup.Residues, Mappings = setup.Mappings, Modes = setup.Modes,
            });
            bool threw = false;
            try { VorbisSetupHeaderParser.Parse(wrong, 2); } catch (InvalidDataException) { threw = true; }
            True(threw, floor.ToString());
        }
        Refused(a with { Order = 0 });
        Refused(a with { Rate = 0 });
        Refused(a with { BarkMapSize = 0 });
        Refused(a with { Books = [4, 0] });      // book 0 has no values
        Refused(a with { Books = [4, 8] });      // there is no book 8
    }
}
