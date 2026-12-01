"""用 Windows 自带 OCR（Windows.Media.Ocr）读图片文字，不装第三方依赖。

用途：本机模型看不到图，但图片往往就是文献里的公式/表格截图，
先用系统 OCR 把文字捞出来，再判断需不需要别的办法。

用法：
    D:/MINICONDA/envs/casimir/python.exe tools/win_ocr.py 图片1.png [图片2.png ...]
"""

from __future__ import annotations

import asyncio
import os
import sys

import winrt.windows.media.ocr as ocr
import winrt.windows.globalization as glob
import winrt.windows.graphics.imaging as img
import winrt.windows.storage as storage


async def _ocr_one(path: str, lang: str) -> str:
    f = await storage.StorageFile.get_file_from_path_async(os.path.abspath(path))
    stream = await f.open_async(storage.FileAccessMode.READ)
    decoder = await img.BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()

    engine = ocr.OcrEngine.try_create_from_language(
        glob.Language(lang))
    if engine is None:
        engine = ocr.OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        return "（系统没有可用的 OCR 语言包）"
    result = await engine.recognize_async(bitmap)
    lines = [ln.text for ln in result.lines]
    return "\n".join(lines)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    crop = None
    for a in sys.argv[1:]:
        if a.startswith("--crop="):
            x, y, w, h = (int(v) for v in a.split("=", 1)[1].split(","))
            crop = (x, y, w, h)
    if not args:
        print(__doc__)
        return 2

    paths = list(args)
    if crop is not None:
        # 裁一块出来再 OCR：看清图角上的注释框有没有压到别的东西
        from PIL import Image
        x, y, w, h = crop
        out = []
        for p in paths:
            q = os.path.join(os.path.dirname(os.path.abspath(p)),
                             f"_crop_{os.path.basename(p)}")
            Image.open(p).crop((x, y, x + w, y + h)).save(q)
            out.append(q)
        paths = out

    for path in paths:
        print(f"\n{'=' * 70}\n{path}\n{'=' * 70}")
        for lang in ("zh-Hans-CN", "en-US"):
            try:
                text = asyncio.run(_ocr_one(path, lang))
            except Exception as exc:                              # noqa: BLE001
                print(f"[{lang}] 失败：{type(exc).__name__}: {exc}")
                continue
            if text.strip():
                print(f"--- {lang} ---")
                print(text)
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
