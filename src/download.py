"""Download one image, shrink it and save it as JPEG."""
import io
import time

from PIL import Image, ImageOps

MAX_BYTES = 25 * 1024 * 1024


def fetch_image(session, url, dst, max_side=640, min_side=160):
    try:
        for wait in (20, 60, 120, None):
            r = session.get(url, timeout=40, stream=True)
            if r.status_code != 429 or wait is None:
                break
            print(f"  too many requests, waiting {wait} s")
            time.sleep(wait)
        if r.status_code != 200:
            return f"http_{r.status_code}"
        data = bytearray()
        for chunk in r.iter_content(1 << 16):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                return "too_big"
        im = Image.open(io.BytesIO(bytes(data)))
        im.load()
        im = ImageOps.exif_transpose(im)
    except Exception as e:
        return "error_" + type(e).__name__
    if min(im.size) < min_side:
        return "too_small"
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(dst, "JPEG", quality=90)
    return "ok"
