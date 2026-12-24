// A DLL around the texture encoders of bc7enc_rdo (Richard Geldreich, Jr., MIT or public domain; https://github.com/richgel999/bc7enc_rdo), for the fixtures and
// comparisons of SpawnDev.Codecs: rgbcx (BC1, BC3, BC4, BC5), bc7enc and bc7e (BC7; bc7e is Binomial LLC's, Apache 2.0). Built by build.bat; the sources are not part of this
// repository.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include "rgbcx.h"
#include "utils.h"
// its last step, which takes the finished blocks, is private; and it prints its settings
#define printf(...) ((void)0)
#define private public
#include "rdo_bc_encoder.h"   // and bc7enc.h, which may be included only once
#undef private
#include "rdo_bc_encoder.cpp"
#undef printf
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

// The rate-distortion pass over finished blocks (in place). format: 1, 3, 4, 5 or 7
// ints: look-back bytes, two matches, moved matches, handling of very smooth areas, threads (1: one part), BC1 blocks of three colours, those with transparent black, approximation
// floats: lambda, smooth block scale (below 0: chosen from lambda), greatest deviation of a smooth block
API int rdo_blocks(int format, const int* ints, const float* floats, const uint8_t* rgba, int width, int height, uint8_t* blocks)
{
    rgbcx::init((rgbcx::bc1_approx_mode)ints[7]);
    utils::image_u8 image(width, height);
    memcpy(&image(0, 0), rgba, (size_t)width * height * 4);
    rdo_bc::rdo_bc_params p;
    p.m_dxgi_format = format == 1 ? DXGI_FORMAT_BC1_UNORM : format == 3 ? DXGI_FORMAT_BC3_UNORM : format == 4 ? DXGI_FORMAT_BC4_UNORM : format == 5 ? DXGI_FORMAT_BC5_UNORM : DXGI_FORMAT_BC7_UNORM;
    p.m_lookback_window_size = (uint32_t)ints[0];
    p.m_rdo_try_2_matches = ints[1] != 0;
    p.m_rdo_allow_relative_movement = ints[2] != 0;
    p.m_rdo_ultrasmooth_block_handling = ints[3] != 0;
    p.m_rdo_multithreading = ints[4] > 1;
    p.m_rdo_max_threads = (uint32_t)ints[4];
    p.m_use_bc1_3color_mode = ints[5] != 0;
    p.m_use_bc1_3color_mode_for_black = ints[6] != 0;
    p.m_bc1_mode = (rgbcx::bc1_approx_mode)ints[7];
    p.m_rdo_lambda = floats[0];
    p.m_custom_rdo_smooth_block_error_scale = floats[1] >= 0;
    if (floats[1] >= 0) p.m_rdo_smooth_block_error_scale = floats[1];
    p.m_rdo_max_smooth_block_std_dev = floats[2];
    rdo_bc::rdo_bc_encoder encoder;
    if (!encoder.init(image, p)) return 0;
    size_t size = (size_t)encoder.get_total_blocks() * (format == 1 || format == 4 ? 8 : 16);
    void* data = format == 1 || format == 4 ? (void*)encoder.m_packed_image8.data() : (void*)encoder.m_packed_image16.data();
    memcpy(data, blocks, size);
    if (!encoder.postprocess_rdo()) return 0;
    memcpy(blocks, data, size);
    return 1;
}

// the scales of its very smooth areas (120 or -1), one float a block
API void rdo_smooth(const uint8_t* rgba, int width, int height, float* scales)
{
    utils::image_u8 image(width, height);
    memcpy(&image(0, 0), rgba, (size_t)width * height * 4);
    image.crop_dup_borders((width + 3) & ~3, (height + 3) & ~3);
    uint32_t w = image.width() / 4, h = image.height() / 4;
    auto s = rdo_bc::compute_block_mse_scales(image, w, h, w * h, false);
    memcpy(scales, s.data(), s.size() * 4);
}

// The pass itself with all its parameters, for blocks of one kind: format 1, 4 (red) or 7; rgba: 16 pixels a block
// ints: look-back bytes, two matches, moved matches, blocks without error stay, 4 weights; floats: lambda, smooth block scale, greatest deviation of a smooth block, greatest rise of a block's error
API int ert_blocks(int format, const int* ints, const float* floats, const uint8_t* rgba, uint8_t* blocks, int n)
{
    rgbcx::init(rgbcx::bc1_approx_mode::cBC1Ideal);
    ert::reduce_entropy_params p;
    p.m_lookback_window_size = (uint32_t)ints[0];
    p.m_try_two_matches = ints[1] != 0;
    p.m_allow_relative_movement = ints[2] != 0;
    p.m_skip_zero_mse_blocks = ints[3] != 0;
    for (int k = 0; k < 4; k++) p.m_color_weights[k] = (uint32_t)ints[4 + k];
    p.m_lambda = floats[0];
    p.m_smooth_block_max_mse_scale = floats[1];
    p.m_max_smooth_block_std_dev = floats[2];
    p.m_max_allowed_rms_increase_ratio = floats[3];
    rdo_bc::rdo_bc_encoder::unpacker_funcs f;
    f.m_mode = rgbcx::bc1_approx_mode::cBC1Ideal;
    f.m_allow_3color_mode = f.m_use_bc1_3color_mode_for_black = true;
    uint32_t bytes = format == 7 ? 16 : 8, modified = 0;
    return ert::reduce_entropy(blocks, (uint32_t)n, bytes, bytes, 4, 4, format == 7 ? 4 : format == 1 ? 3 : 1, (const ert::color_rgba*)rgba, p, modified,
        format == 7 ? f.unpack_bc7_block : format == 1 ? f.unpack_bc1_block : f.unpack_bc4_block, &f);
}
