// The reference GDeflate compressor and decompressor as a DLL for the fixture scripts (gdeflate_reference.py): Microsoft's GDeflate
// (github.com/microsoft/DirectStorage, folder GDeflate/GDeflate, Apache 2.0) on NVIDIA's libdeflate (github.com/NVIDIA/libdeflate, MIT and
// Apache 2.0), neither changed. Built by build.bat.

#include <cstdio>
#include "GDeflate.h"

extern "C" __declspec(dllexport) long long gdeflateref_bound(unsigned long long size)
{
    return (long long)GDeflate::CompressBound((size_t)size);
}

// The stream's length, or -1. Levels 0 to 12.
extern "C" __declspec(dllexport) long long gdeflateref_encode(const unsigned char* in, unsigned long long size, unsigned level, unsigned char* out, unsigned long long capacity)
{
    size_t n = (size_t)capacity;
    return GDeflate::Compress(out, &n, in, (size_t)size, level, GDeflate::COMPRESS_SINGLE_THREAD) ? (long long)n : -1;
}

// 1 when the stream decodes to size bytes.
extern "C" __declspec(dllexport) int gdeflateref_decode(const unsigned char* in, unsigned long long length, unsigned char* out, unsigned long long size)
{
    return GDeflate::Decompress(out, (size_t)size, in, (size_t)length, 1) ? 1 : 0;
}
