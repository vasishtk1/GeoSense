"""Image resizing. Kept free of TensorFlow so worker processes start fast."""

import io
import zipfile

from PIL import Image


def resize_jpeg(data, short_side=256, max_long=512, quality=90):
    """Resize so the shorter side is `short_side`, keeping the aspect ratio.

    The final square crop is left to training time. Extremely wide images
    are center cropped so the long side is at most `max_long`.
    """
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    scale = short_side / min(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    im.draft("RGB", (nw, nh))  # lets the JPEG decoder skip detail we will throw away
    im = im.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC)
    if nw > max_long:
        left = (nw - max_long) // 2
        im = im.crop((left, 0, left + max_long, nh))
    elif nh > max_long:
        top = (nh - max_long) // 2
        im = im.crop((0, top, nw, top + max_long))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def resize_chunk(task):
    """Worker job: resize a list of images from one zip.

    task is (zip_path, member_names, resize_options). Returns one entry per
    member: the resized JPEG bytes, or None if the image could not be read.
    """
    zip_path, members, options = task
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for member in members:
            try:
                out.append(resize_jpeg(z.read(member), **options))
            except Exception:
                out.append(None)
    return out
