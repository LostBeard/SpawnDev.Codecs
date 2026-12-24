// A DLL around the texture encoders of bc7enc_rdo (Richard Geldreich, Jr., MIT or public domain; https://github.com/richgel999/bc7enc_rdo), for the fixtures and
// comparisons of SpawnDev.Codecs: rgbcx (BC1, BC3, BC4, BC5) and bc7enc (BC7). Built by build.bat; the sources are not part of this repository.
#include <math.h>
#include "rgbcx.h"
#include "bc7enc.h"

#define API extern "C" __declspec(dllexport)

// approximation: 0 ideal, 1 NVIDIA, 2 AMD, 3 ideal with rounded colours
API void bc_init(int approximation)
{
    rgbcx::init((rgbcx::bc1_approx_mode)approximation);
    bc7enc_compress_block_init();
}

// n blocks of 16 RGBA pixels, one after the other
API void bc1_blocks(int level, const uint8_t* rgba, uint8_t* out, int n, int three, int black)
{
    for (int i = 0; i < n; i++) rgbcx::encode_bc1((uint32_t)level, out + 8 * i, rgba + 64 * i, three != 0, black != 0);
}

// radius below 0: encode_bc4 (the channel's whole range); else encode_bc4_hq. channel: 0 to 3
API void bc4_blocks(const uint8_t* rgba, uint8_t* out, int stride, int n, int channel, int radius, int modes)
{
    for (int i = 0; i < n; i++)
    {
        if (radius < 0) rgbcx::encode_bc4(out + stride * i, rgba + 64 * i + channel, 4);
        else rgbcx::encode_bc4_hq(out + stride * i, rgba + 64 * i + channel, 4, (uint32_t)radius, (uint32_t)modes);
    }
}

API void bc1_unpack(const uint8_t* blocks, uint8_t* rgba, int n, int approximation)
{
    for (int i = 0; i < n; i++) rgbcx::unpack_bc1(blocks + 8 * i, rgba + 64 * i, true, (rgbcx::bc1_approx_mode)approximation);
}

API void bc4_unpack(const uint8_t* blocks, int stride, uint8_t* values, int n)
{
    for (int i = 0; i < n; i++) rgbcx::unpack_bc4(blocks + stride * i, values + 16 * i, 1);
}

// ints: mode mask, partitions, uber level, perceptual, least squares, filter bank, force alpha, quantized mode 6 ends, biased mode 1 p-bits, 4 weights (13 in all)
// floats: p-bit 1 weight, error weights of modes 1, 5, 6 and 7, low frequency partition weight (6 in all)
API void bc7_blocks(const int* ints, const float* floats, const uint8_t* rgba, uint8_t* out, int n)
{
    bc7enc_compress_block_params p;
    bc7enc_compress_block_params_init(&p);
    p.m_mode_mask = (uint32_t)ints[0];
    p.m_max_partitions = (uint32_t)ints[1];
    p.m_uber_level = (uint32_t)ints[2];
    p.m_perceptual = ints[3] != 0;
    p.m_try_least_squares = ints[4] != 0;
    p.m_mode17_partition_estimation_filterbank = ints[5] != 0;
    p.m_force_alpha = ints[6] != 0;
    p.m_quant_mode6_endpoints = ints[7] != 0;
    p.m_bias_mode1_pbits = ints[8] != 0;
    for (int k = 0; k < 4; k++) p.m_weights[k] = (uint32_t)ints[9 + k];
    p.m_pbit1_weight = floats[0];
    p.m_mode1_error_weight = floats[1];
    p.m_mode5_error_weight = floats[2];
    p.m_mode6_error_weight = floats[3];
    p.m_mode7_error_weight = floats[4];
    p.m_low_frequency_partition_weight = floats[5];
    for (int i = 0; i < n; i++) bc7enc_compress_block(out + 16 * i, rgba + 64 * i, &p);
}
