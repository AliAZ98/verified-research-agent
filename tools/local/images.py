"""Image utilities with Pillow: metadata, resize, crop, convert, compare, plus optional OCR and an optional
vision-language model description (through Ollama). Outputs go to outputs/images; originals are never changed."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil

from config.settings import get_settings
from core import http
from core.exceptions import MissingDependencyError, ToolError
from core.permissions import safe_path
from core.tool_registry import agent_tool


def _open(path: str):
    from PIL import Image

    file = safe_path(path)
    if not file.is_file():
        raise ToolError(f"{file} does not exist.")
    try:
        return Image.open(file), file
    except Exception as e:
        raise ToolError(f"{file.name} is not a readable image ({type(e).__name__}).") from e


def _out(name: str):
    out = safe_path(get_settings().outputs_dir / "images" / name, write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


@agent_tool(category="local", provider="pillow", tags=["image", "metadata", "exif", "size", "info"],
            dependencies=["PIL"])
def image_info(path: str) -> str:
    """Shows an image's format, size, mode (channels), bit depth, file size, EXIF metadata (camera, date, GPS
    presence) and basic pixel statistics.

    Args:
        path: Image path inside the allowed folders.
    """
    from PIL import ExifTags, ImageStat

    img, file = _open(path)
    with img:
        lines = [f"{file.name}: {img.format}, {img.width}x{img.height}, mode {img.mode}, "
                 f"{file.stat().st_size / 1024:.1f} KB, frames {getattr(img, 'n_frames', 1)}"]
        try:
            stat = ImageStat.Stat(img.convert("RGB") if img.mode not in ("L", "RGB") else img)
            lines.append(f"Per-channel mean {[round(m, 1) for m in stat.mean]}, std {[round(s, 1) for s in stat.stddev]}, "
                         f"min/max {stat.extrema}")
        except Exception:
            pass
        exif = img.getexif()
        if exif:
            named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            keep = {k: str(v)[:60] for k, v in named.items() if k in ("Make", "Model", "DateTime", "Software",
                                                                      "Orientation", "XResolution", "YResolution")}
            lines.append(f"EXIF: {keep or 'present'}; GPS data: {'yes' if 34853 in exif else 'no'}")
        else:
            lines.append("EXIF: none")
    return "\n".join(lines)


@agent_tool(category="local", provider="pillow", tags=["image", "resize", "scale", "thumbnail"],
            dependencies=["PIL"], writes_local=True)
def resize_image(path: str, width: int = 0, height: int = 0, keep_aspect: bool = True) -> str:
    """Resizes an image and saves the result to outputs/images (the original is unchanged).

    Args:
        path: Image path inside the allowed folders.
        width: Target width in pixels (0 = derive from height).
        height: Target height in pixels (0 = derive from width).
        keep_aspect: Keep the aspect ratio (fit inside width x height).
    """
    from PIL import Image

    img, file = _open(path)
    if not width and not height:
        raise ToolError("Give width, height or both.")
    with img:
        w, h = img.size
        if keep_aspect:
            scale = min((width or 10**9) / w, (height or 10**9) / h)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
        else:
            size = (width or w, height or h)
        out = _out(f"{file.stem}_{size[0]}x{size[1]}{file.suffix}")
        img.resize(size, Image.Resampling.LANCZOS).save(out)
    return f"Saved {size[0]}x{size[1]} image to {out}"


@agent_tool(category="local", provider="pillow", tags=["image", "crop", "region", "patch"], dependencies=["PIL"],
            writes_local=True)
def crop_image(path: str, left: int, top: int, right: int, bottom: int) -> str:
    """Crops a rectangle from an image and saves it to outputs/images.

    Args:
        path: Image path inside the allowed folders.
        left: Left x coordinate in pixels.
        top: Top y coordinate in pixels.
        right: Right x coordinate (exclusive).
        bottom: Bottom y coordinate (exclusive).
    """
    img, file = _open(path)
    with img:
        if not (0 <= left < right <= img.width and 0 <= top < bottom <= img.height):
            raise ToolError(f"Box ({left},{top},{right},{bottom}) is outside the {img.width}x{img.height} image.")
        out = _out(f"{file.stem}_crop_{left}_{top}_{right}_{bottom}{file.suffix}")
        img.crop((left, top, right, bottom)).save(out)
    return f"Saved {right - left}x{bottom - top} crop to {out}"


@agent_tool(category="local", provider="pillow", tags=["image", "convert", "format", "png", "jpg", "webp"],
            dependencies=["PIL"], writes_local=True)
def convert_image(path: str, target_format: str = "png", grayscale: bool = False) -> str:
    """Converts an image to another format (png, jpg, webp, bmp, tiff), optionally to grayscale.

    Args:
        path: Image path inside the allowed folders.
        target_format: Output format.
        grayscale: Convert to single-channel grayscale.
    """
    img, file = _open(path)
    fmt = target_format.lower().replace("jpeg", "jpg")
    if fmt not in ("png", "jpg", "webp", "bmp", "tiff"):
        raise ToolError("target_format must be png, jpg, webp, bmp or tiff.")
    with img:
        conv = img.convert("L") if grayscale else img
        if fmt == "jpg" and conv.mode in ("RGBA", "P", "LA"):
            conv = conv.convert("RGB")
        out = _out(f"{file.stem}{'_gray' if grayscale else ''}.{fmt}")
        conv.save(out, "JPEG" if fmt == "jpg" else fmt.upper())
    return f"Saved {out}"


@agent_tool(category="local", provider="pillow + numpy", tags=["image", "compare", "difference", "psnr", "mse",
            "duplicate"], dependencies=["PIL", "numpy"])
def compare_images(path_a: str, path_b: str) -> str:
    """Compares two images: sizes, exact-duplicate check, MSE, PSNR and mean absolute difference (after resizing B
    to A if needed), and a perceptual average-hash distance.

    Args:
        path_a: First image.
        path_b: Second image.
    """
    import numpy as np

    a, fa = _open(path_a)
    b, fb = _open(path_b)
    with a, b:
        same_bytes = hashlib.sha256(fa.read_bytes()).digest() == hashlib.sha256(fb.read_bytes()).digest()
        a_rgb, b_rgb = a.convert("RGB"), b.convert("RGB")
        resized = b_rgb.size != a_rgb.size
        if resized:
            b_rgb = b_rgb.resize(a_rgb.size)
        x, y = np.asarray(a_rgb, dtype=np.float64), np.asarray(b_rgb, dtype=np.float64)
        mse = float(((x - y) ** 2).mean())
        psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)

        def ahash(img):
            small = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float64)
            return (small > small.mean()).flatten()

        hamming = int((ahash(a) != ahash(b)).sum())
    return (f"A: {fa.name} {a.size}, B: {fb.name} {b.size}{' (B resized to A)' if resized else ''}\n"
            f"- identical files: {same_bytes}\n- MSE {mse:.2f}, PSNR {psnr:.2f} dB, mean abs diff "
            f"{float(np.abs(x - y).mean()):.2f}\n- average-hash distance {hamming}/64 "
            f"({'near-duplicate' if hamming <= 5 else 'different content'})")


@agent_tool(category="local", provider="tesseract (pytesseract)", tags=["ocr", "image", "text", "scan"],
            dependencies=["pytesseract", "PIL"], executables=["tesseract"])
def ocr_image(path: str, language: str = "eng") -> str:
    """Extracts printed text from an image with Tesseract OCR (needs the tesseract program and pytesseract).

    Args:
        path: Image path inside the allowed folders.
        language: Tesseract language code(s), e.g. 'eng', 'tur', 'eng+tur'.
    """
    import pytesseract

    if shutil.which("tesseract") is None:
        raise MissingDependencyError("Install Tesseract OCR and add it to PATH (see docs/tool_catalog.md).")
    img, file = _open(path)
    with img:
        text = pytesseract.image_to_string(img, lang=language)
    return f"OCR text of {file.name}:\n{text.strip() or '(no text found)'}"


@agent_tool(category="local", provider="ollama vision model", tags=["image", "describe", "vision", "vlm", "caption"],
            api_key_env=["VLM_MODEL"], requires_network=False, dependencies=["PIL"])
def describe_image(path: str, question: str = "Describe this image in detail.") -> str:
    """Asks a local vision-language model (served by Ollama, set VLM_MODEL e.g. 'qwen2.5vl:7b') about an image.

    Args:
        path: Image path inside the allowed folders.
        question: What to ask about the image.
    """
    model = os.environ.get("VLM_MODEL")
    img, file = _open(path)
    with img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=90)
    payload = {"model": model, "stream": False,
               "messages": [{"role": "user", "content": question,
                             "images": [base64.b64encode(buf.getvalue()).decode()]}]}
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    data = http.post_json(f"{base}/api/chat", payload, provider="ollama", timeout=180, allow_private=True)
    return f"{model} on {file.name} (model output, may be wrong):\n{data.get('message', {}).get('content', '')}"
