import io
import zipfile

from PIL import Image

from data.images import resize_chunk, resize_jpeg


def _jpeg(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 160, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_resize_keeps_aspect_ratio():
    im = Image.open(io.BytesIO(resize_jpeg(_jpeg(910, 512))))
    assert im.size == (455, 256)


def test_resize_crops_panoramas():
    im = Image.open(io.BytesIO(resize_jpeg(_jpeg(3000, 500))))
    assert im.size == (512, 256)


def test_resize_chunk_marks_broken_images(tmp_path):
    zpath = tmp_path / "00.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("00/a.jpg", _jpeg(682, 512))
        z.writestr("00/b.jpg", b"not an image")
    out = resize_chunk((str(zpath), ["00/a.jpg", "00/b.jpg"], {}))
    assert out[0] is not None and out[1] is None
