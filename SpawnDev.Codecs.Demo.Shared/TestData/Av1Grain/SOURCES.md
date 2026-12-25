# Film grain estimated from noisy films

What libaom v3.15.3's own functions make of small noisy films: `aom_wiener_denoise_2d`, `aom_flat_block_finder_run`, `aom_noise_model_update` and `aom_noise_model_get_grain_parameters`
(aom_dsp/noise_model.c), called by `scripts/video/libaom_ref/grain_model_ref.c`. The films are made by `scripts/video/libaom_ref/make_grain_films.py`, in integers, and by the tests themselves
(`NoisyPicture` in `CodecsTestBase.Av1DenoiseTests.cs`): five pictures each, whose noise is twice as strong from the fourth on.

    make_grain_films.py m420_8.yuv 160 128 420 8 5 12 m420_8.given.yuv        grain_model_ref m420_8.yuv 160 128 420 8 25 m420_8 given
    make_grain_films.py m444_10.yuv 96 128 444 10 5 10 m444_10.given.yuv      grain_model_ref m444_10.yuv 96 128 444 10 25 m444_10 given
    make_grain_films.py m422_8.yuv 130 98 422 8 5 14 m422_8.given.yuv         grain_model_ref m422_8.yuv 130 98 422 8 25 m422_8 given
    make_grain_films.py m420_12.yuv 128 98 420 12 5 8 m420_12.given.yuv       grain_model_ref m420_12.yuv 128 98 420 12 25 m420_12 given

`*.tbl`: the grain tables, with the film without its noise given (`given`). `m420_8_clean.bin.gz`, `m444_10_clean.bin.gz`: the first picture of those films as the denoiser leaves it at
`--denoise-noise-level` 50 and 25 (without `given`).

Built with `cl /O2 /I<libaom> /I<its build folder> /FIgrain_model_ffts.h grain_model_ref.c <libaom>/aom_dsp/noise_model.c noise_util.c grain_table.c grain_model_fft.c aom.lib`: the reference build
has no encoder, so its table of functions has no Fourier transforms.
