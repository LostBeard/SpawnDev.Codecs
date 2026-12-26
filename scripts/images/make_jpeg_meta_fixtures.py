"""JPEG files with metadata as Pillow (libjpeg-turbo) writes them, for JpegDecoderGpu_Metadata_.

usage: py -3.13 make_jpeg_meta_fixtures.py <folder>      (TestData/JpegMeta)

  pillow.jpg            EXIF (big-endian, Orientation 8), XMP, an sRGB profile, a comment, 300 x 299 dots per inch
  pillow.exif/.xmp/.icc what is in it, without the segments' own headers
"""
import io
import os
import sys

from PIL import Image, ImageCms

folder = sys.argv[1]
os.makedirs(folder, exist_ok=True)

picture = Image.new("RGB", (40, 24))
picture.putdata([(x * 6, y * 10, (x * y) & 255) for y in range(24) for x in range(40)])
exif = Image.Exif()
exif[0x0112] = 8
exif[0x010E] = "a caption"
exif[0x013B] = "nobody"
xmp = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/></x:xmpmeta>"
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
out = io.BytesIO()
picture.save(out, "JPEG", quality=80, exif=exif, xmp=xmp, icc_profile=icc, comment="made by Pillow: ü", dpi=(300, 299))

back = Image.open(io.BytesIO(out.getvalue()))
assert back.info["icc_profile"] == icc and back.info["xmp"] == xmp and back.info["dpi"] == (300, 299)
assert back.info["comment"].decode() == "made by Pillow: ü" and back.getexif()[0x0112] == 8
block = back.info["exif"]
for name, data in (("pillow.jpg", out.getvalue()), ("pillow.exif", block[6:] if block.startswith(b"Exif\0\0") else block), ("pillow.xmp", xmp), ("pillow.icc", icc)):
    open(os.path.join(folder, name), "wb").write(data)
    print(name, len(data))
