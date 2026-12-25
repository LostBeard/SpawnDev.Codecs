# AV1 files with uneven transform splits

Inter blocks whose luma transforms have more than one size, in frames with a loop filter. None of libaom's test vectors has one (counted over all 242, 2026-12-25), and libaom at its default
settings makes few (1 block in 331 in one test), so its smallest blocks are large here. The picture is ffmpeg's own Mandelbrot source: nobody's film. Made with ffmpeg 8.1 and its libaom:

    ffmpeg -f lavfi -i "mandelbrot=s=176x144:r=25:start_scale=0.3:end_scale=0.05:end_pts=60" -frames:v 8 -c:v libaom-av1 -cpu-used 0 -crf 32 -b:v 0 -threads 1 -row-mt 0
      -tiles 1x1 -aom-params min-partition-size=16 -pix_fmt yuv420p -flags +bitexact -fflags +bitexact uneven16.ivf

`uneven32_10bit.ivf`: `-crf 28`, `min-partition-size=32`, `-pix_fmt yuv420p10le`.

| File | Pictures | Inter blocks with coefficients | of them uneven (libaom's `inspect -ts -bs -s -r`) |
| --- | --- | --- | --- |
| uneven16.ivf | 8 | 185 | 20 |
| uneven32_10bit.ivf | 8 | 98 | 16 |

The `.md5` files hold the MD5 of each picture (planar, two bytes a sample with 10 bits) as `ffmpeg -c:v libdav1d -f framemd5` gives it; `-c:v libaom-av1` gives the same.
