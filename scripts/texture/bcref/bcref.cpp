// A DLL around the texture encoders of bc7enc_rdo (Richard Geldreich, Jr., MIT or public domain; https://github.com/richgel999/bc7enc_rdo), for the fixtures and
// comparisons of SpawnDev.Codecs: rgbcx (BC1, BC3, BC4, BC5), bc7enc and bc7e (BC7; bc7e is Binomial LLC's, Apache 2.0). Built by build.bat; the sources are not part of this
// repository.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "rgbcx.h"
#include "bc7enc.h"
namespace bc7e
{
#include "bc7e.cpp"
}

#define API extern "C" __declspec(dllexport)

// approximation: 0 ideal, 1 NVIDIA, 2 AMD, 3 ideal with rounded colours
API void bc_init(int approximation)
{
    rgbcx::init((rgbcx::bc1_approx_mode)approximation);
    bc7enc_compress_block_init();
    bc7e::bc7e_compress_block_init();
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

// a bc7e_compress_block_params as ints, in its order: partitions of modes 0 to 7 (8), weights (4), uber level, refinement passes, rotations of mode 4, index kinds of mode 4,
// rotations of mode 5, first uber attempts (6), perceptual, p-bit search, mode 6 only (3); opaque: partitions to try of modes 1 and 3, 0, 2 (3), modes 0 to 6 (7); alpha: partitions to
// try of mode 7, 4 weight factors of modes 6 and 7 (5), modes 4 to 7, rotations of 4 and of 5 (6). 42 in all
static void put_params(bc7e::bc7e_compress_block_params& p, int* v, bool read)
{
    auto u = [&](uint32_t& f) { if (read) *v = (int)f; else f = (uint32_t)*v; v++; };
    auto b = [&](bool& f) { if (read) *v = f; else f = *v != 0; v++; };
    for (int i = 0; i < 8; i++) u(p.m_max_partitions_mode[i]);
    for (int i = 0; i < 4; i++) u(p.m_weights[i]);
    u(p.m_uber_level); u(p.m_refinement_passes); u(p.m_mode4_rotation_mask); u(p.m_mode4_index_mask); u(p.m_mode5_rotation_mask); u(p.m_uber1_mask);
    b(p.m_perceptual); b(p.m_pbit_search); b(p.m_mode6_only);
    u(p.m_opaque_settings.m_max_mode13_partitions_to_try); u(p.m_opaque_settings.m_max_mode0_partitions_to_try); u(p.m_opaque_settings.m_max_mode2_partitions_to_try);
    for (int i = 0; i < 7; i++) b(p.m_opaque_settings.m_use_mode[i]);
    u(p.m_alpha_settings.m_max_mode7_partitions_to_try);
    for (int i = 0; i < 4; i++) u(p.m_alpha_settings.m_mode67_error_weight_mul[i]);
    b(p.m_alpha_settings.m_use_mode4); b(p.m_alpha_settings.m_use_mode5); b(p.m_alpha_settings.m_use_mode6); b(p.m_alpha_settings.m_use_mode7);
    b(p.m_alpha_settings.m_use_mode4_rotation); b(p.m_alpha_settings.m_use_mode5_rotation);
}

// preset 0 ultrafast to 6 slowest
API void bc7e_preset(int preset, int perceptual, int* ints)
{
    bc7e::bc7e_compress_block_params p = {};
    bool per = perceptual != 0;
    switch (preset)
    {
        case 0: bc7e::bc7e_compress_block_params_init_ultrafast(&p, per); break;
        case 1: bc7e::bc7e_compress_block_params_init_veryfast(&p, per); break;
        case 2: bc7e::bc7e_compress_block_params_init_fast(&p, per); break;
        case 3: bc7e::bc7e_compress_block_params_init_basic(&p, per); break;
        case 4: bc7e::bc7e_compress_block_params_init_slow(&p, per); break;
        case 5: bc7e::bc7e_compress_block_params_init_veryslow(&p, per); break;
        default: bc7e::bc7e_compress_block_params_init_slowest(&p, per); break;
    }
    put_params(p, ints, true);
}

API void bc7e_blocks(const int* ints, const uint8_t* rgba, uint8_t* out, int n)
{
    bc7e::bc7e_compress_block_params p = {};
    put_params(p, const_cast<int*>(ints), false);
    bc7e::bc7e_compress_blocks((uint32_t)n, (uint64_t*)out, (const uint32_t*)rgba, &p);
}
