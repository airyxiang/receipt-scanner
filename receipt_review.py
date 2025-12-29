#!/usr/bin/env python3
"""
Receipt review tool for scanned takeaway receipts.

Workflow:
1) Scan current directory for image files
2) (Optional) OCR each image and extract the amount
3) (Optional) Detect near-duplicate receipts
4) Review: adjust amount and decide whether to keep each receipt
5) Export kept receipts to a single multi-page PDF
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import TYPE_CHECKING

try:
    from PIL import Image, ImageOps
except ModuleNotFoundError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image as PillowImageModule
    from PIL import ImageOps as PillowImageOpsModule
    import numpy as np


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

AMOUNT_KEYWORDS = (
    "合计",
    "总计",
    "应付",
    "实付",
    "支付",
    "付款",
    "金额",
    "小计",
    "合 计",
    "总 计",
)


@dataclass
class ReceiptItem:
    path: Path
    predicted_amount: Decimal | None = None
    keep: bool = True
    final_amount: Decimal | None = None
    dup_group: int | None = None


def setup_logging(log_level: str, log_file: Path | None) -> logging.Logger:
    logger = logging.getLogger("receipt_review")
    logger.handlers.clear()
    logger.propagate = False

    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def pillow_available() -> bool:
    return Image is not None and ImageOps is not None


def list_images(directory: Path) -> list[Path]:
    files: list[Path] = []
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        if entry.name.startswith("."):
            continue
        if entry.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            files.append(entry)
    return sorted(files, key=lambda p: p.name.lower())


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def dhash(image: Image.Image, size: tuple[int, int] = (9, 8)) -> int:
    gray = image.convert("L").resize(size, Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    width, height = gray.size
    result = 0
    bit_index = 0
    for y in range(height):
        row_start = y * width
        for x in range(width - 1):
            left = pixels[row_start + x]
            right = pixels[row_start + x + 1]
            if left > right:
                result |= 1 << bit_index
            bit_index += 1
    return result


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def prepare_for_ocr(image: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(image)
    img = img.convert("L")
    img = ImageOps.autocontrast(img)
    return img


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def rapidocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


def run_tesseract(image: Image.Image, lang: str, psm: int = 6) -> str:
    if not tesseract_available():
        raise RuntimeError("tesseract not found in PATH")

    with tempfile.TemporaryDirectory() as temp_dir:
        img_path = Path(temp_dir) / "input.png"
        image.save(img_path, format="PNG")

        cmd = [
            "tesseract",
            str(img_path),
            "stdout",
            "-l",
            lang,
            "--psm",
            str(psm),
        ]
        completed = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "tesseract failed")
        return completed.stdout


def run_rapidocr(image: Image.Image, engine: object) -> str:
    import numpy as np

    img = ImageOps.exif_transpose(image).convert("RGB")
    img_np: np.ndarray = np.array(img)

    result, _elapsed = engine(img_np)
    if not result:
        return ""

    lines: list[str] = []
    for _box, text, _score in result:
        if text:
            lines.append(str(text))
    return "\n".join(lines)


def normalize_ocr_text(text: str) -> str:
    translation = str.maketrans(
        {
            "，": ",",
            "。": ".",
            "：": ":",
            "（": "(",
            "）": ")",
            "￥": "¥",
            "\u00a0": " ",
        }
    )
    return text.translate(translation)


_MONEY_RE = re.compile(
    r"(?P<prefix>[¥￥]?\s*)"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
)


def parse_amount_from_text(text: str) -> Decimal | None:
    cleaned = normalize_ocr_text(text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    candidates: list[tuple[int, Decimal]] = []

    def score_candidate(line: str, raw: str, prefix: str) -> int:
        score = 0
        normalized_line = line.replace(" ", "")
        if any(keyword.replace(" ", "") in normalized_line for keyword in AMOUNT_KEYWORDS):
            score += 10
        if prefix.strip() in {"¥"}:
            score += 5
        if "." in raw:
            score += 3
            if len(raw.split(".", 1)[1]) == 2:
                score += 4
        if normalized_line.endswith(raw.replace(",", "")):
            score += 1
        return score

    def to_decimal(num_str: str) -> Decimal | None:
        try:
            return Decimal(num_str.replace(",", ""))
        except InvalidOperation:
            return None

    for line in lines:
        for match in _MONEY_RE.finditer(line):
            raw = match.group("num")
            prefix = match.group("prefix") or ""
            value = to_decimal(raw)
            if value is None:
                continue
            score = score_candidate(line, raw, prefix)
            if "." not in raw and Decimal(1900) <= value <= Decimal(2100):
                score -= 10
            if Decimal("0.01") <= value <= Decimal("50000"):
                score += 2
            candidates.append((score, value))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x[0], x[1]))
    best = candidates[-1][1]
    return best.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def detect_duplicates(items: list[ReceiptItem], threshold: int) -> list[list[int]]:
    hashes: list[int] = []
    for item in items:
        with Image.open(item.path) as img:
            hashes.append(dhash(img))

    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if hamming_distance(hashes[i], hashes[j]) <= threshold:
                union(i, j)

    buckets: dict[int, list[int]] = {}
    for i in range(len(items)):
        buckets.setdefault(find(i), []).append(i)

    groups = [group for group in buckets.values() if len(group) > 1]
    groups.sort(key=lambda g: min(g))

    for group_index, group in enumerate(groups):
        for idx in group:
            items[idx].dup_group = group_index

    return groups


def detect_exact_duplicates(items: list[ReceiptItem]) -> list[list[int]]:
    buckets: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        buckets.setdefault(md5_file(item.path), []).append(i)
    groups = [idxs for idxs in buckets.values() if len(idxs) > 1]
    for group_index, group in enumerate(groups):
        for idx in group:
            items[idx].dup_group = group_index
    return groups


def prompt_yes_no(prompt: str, default_yes: bool = True) -> bool:
    suffix = "[Y/n]" if default_yes else "[y/N]"
    while True:
        raw = input(f"{prompt} {suffix} ").strip().lower()
        if not raw:
            return default_yes
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please input y or n.")


def prompt_amount(prompt: str, default: Decimal | None) -> Decimal:
    while True:
        if default is None:
            raw = input(f"{prompt}: ").strip()
        else:
            raw = input(f"{prompt} [{default}]: ").strip()
            if raw == "":
                return default
        try:
            value = Decimal(raw)
        except InvalidOperation:
            print("Invalid number, try again (e.g., 12.34).")
            continue
        if value < 0:
            print("Amount must be non-negative.")
            continue
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def export_pdf(items: list[ReceiptItem], output_path: Path, max_dim: int) -> None:
    kept = [item for item in items if item.keep]
    if not kept:
        raise RuntimeError("No receipts selected to export.")

    images: list[Image.Image] = []
    for item in kept:
        img = Image.open(item.path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        scale = min(1.0, max_dim / max(width, height))
        if scale < 1.0:
            img = img.resize(
                (int(width * scale), int(height * scale)),
                Image.Resampling.LANCZOS,
            )
        images.append(img)

    first, rest = images[0], images[1:]
    first.save(output_path, format="PDF", save_all=True, append_images=rest)
    for img in images:
        img.close()

def process_receipts(
    directory: Path,
    *,
    lang: str,
    no_ocr: bool,
    ocr_engine: str,
    near_dups: bool,
    dup_threshold: int,
    logger: logging.Logger,
) -> tuple[list[ReceiptItem], list[list[int]]]:
    image_paths = list_images(directory)
    if not image_paths:
        raise FileNotFoundError(f"No receipt images found in {directory}")

    items = [ReceiptItem(path=p) for p in image_paths]
    logger.info("Found %d images", len(items))

    if not no_ocr:
        logger.info("Running OCR for %d images (engine=%s)", len(items), ocr_engine)
        rapidocr_engine: object | None = None
        if ocr_engine == "tesseract":
            if not tesseract_available():
                raise RuntimeError("tesseract not found in PATH")
        elif ocr_engine == "rapidocr":
            if not rapidocr_available():
                raise RuntimeError(
                    "rapidocr-onnxruntime is not installed. "
                    "Install with: python -m pip install -r requirements.txt"
                )
            from rapidocr_onnxruntime import RapidOCR

            rapidocr_engine = RapidOCR()
        else:
            raise ValueError(f"Unknown OCR engine: {ocr_engine}")

        for idx, item in enumerate(items, start=1):
            try:
                with Image.open(item.path) as img:
                    if ocr_engine == "tesseract":
                        prepared = prepare_for_ocr(img)
                        text = run_tesseract(prepared, lang=lang)
                    else:
                        text = run_rapidocr(img, engine=rapidocr_engine)
                item.predicted_amount = parse_amount_from_text(text)
                logger.debug(
                    "OCR done file=%s predicted_amount=%s",
                    item.path.name,
                    item.predicted_amount,
                )
            except Exception:  # noqa: BLE001 - boundary around OCR subprocess
                logger.exception("OCR failed for %s", item.path)
            if idx == 1 or idx == len(items) or idx % 5 == 0:
                logger.info("OCR progress %d/%d", idx, len(items))

    dup_groups: list[list[int]] = []
    if len(items) >= 2:
        if near_dups:
            logger.info("Detecting near-duplicates (threshold=%d)", dup_threshold)
            dup_groups = detect_duplicates(items, threshold=dup_threshold)
        else:
            logger.info("Detecting exact duplicates (md5)")
            dup_groups = detect_exact_duplicates(items)

    if dup_groups:
        logger.info("Detected %d duplicate groups", len(dup_groups))
    else:
        logger.info("No duplicate groups detected")

    return items, dup_groups


def receipts_to_json(
    items: list[ReceiptItem],
    dup_groups: list[list[int]],
    *,
    directory: Path,
) -> str:
    payload = {
        "dir": str(directory),
        "count": len(items),
        "duplicates": dup_groups,
        "items": [
            {
                "path": str(item.path),
                "filename": item.path.name,
                "predicted_amount": (
                    None if item.predicted_amount is None else str(item.predicted_amount)
                ),
                "dup_group": item.dup_group,
            }
            for item in items
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Scan receipts in current directory, review amounts, export to PDF."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path.cwd(),
        help="Directory to scan for receipt images (default: current directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("receipts.pdf"),
        help="Output PDF filename (default: receipts.pdf).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="chi_sim+eng",
        help="Tesseract language (only used when --ocr-engine=tesseract). Default: chi_sim+eng.",
    )
    parser.add_argument(
        "--ocr-engine",
        type=str,
        default="rapidocr",
        choices=["rapidocr", "tesseract"],
        help="OCR engine (default: rapidocr).",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip OCR and require manual amount entry.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Batch mode: process receipts and exit (no interactive review).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="In batch mode, output JSON to stdout (no human-readable prints).",
    )
    parser.add_argument(
        "--dup-threshold",
        type=int,
        default=6,
        help="dHash Hamming distance threshold for duplicates (default: 6).",
    )
    parser.add_argument(
        "--near-dups",
        action="store_true",
        help="Detect near-duplicates via perceptual hash (more sensitive).",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=2200,
        help="Max pixel dimension when exporting to PDF (default: 2200).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: INFO.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("receipt_review.log"),
        help="Log file path (default: receipt_review.log).",
    )
    args = parser.parse_args(argv)

    logger = setup_logging(args.log_level, args.log_file)
    logger.info("Starting receipt review (dir=%s)", args.dir)

    if not pillow_available():
        print(
            "Missing dependency: Pillow.\n"
            "Install with: python -m pip install -r requirements.txt"
        )
        logger.error("Missing dependency: Pillow")
        return 1

    try:
        items, dup_groups = process_receipts(
            args.dir,
            lang=args.lang,
            no_ocr=args.no_ocr,
            ocr_engine=args.ocr_engine,
            near_dups=args.near_dups,
            dup_threshold=args.dup_threshold,
            logger=logger,
        )
    except FileNotFoundError:
        print(f"No receipt images found in {args.dir}")
        logger.warning("No receipt images found in %s", args.dir)
        return 1
    except Exception as exc:  # noqa: BLE001 - boundary for CLI errors
        print(f"Processing failed: {exc}")
        logger.exception("Processing failed")
        return 1

    if args.batch:
        if args.json:
            print(receipts_to_json(items, dup_groups, directory=args.dir))
        else:
            print(f"Processed {len(items)} receipts.")
        return 0

    if dup_groups:
        print("Possible duplicates:")
        for group_index, group in enumerate(dup_groups, start=1):
            names = ", ".join(f"{i + 1}:{items[i].path.name}" for i in group)
            print(f"  Group {group_index}: {names}")
        print()

    print("Receipts:")
    for idx, item in enumerate(items, start=1):
        amount = item.predicted_amount
        dup = f" dup={item.dup_group + 1}" if item.dup_group is not None else ""
        print(f"  [{idx}] {item.path.name}  amount={amount}{dup}")
    print()

    for idx, item in enumerate(items, start=1):
        dup = f"(duplicate group {item.dup_group + 1}) " if item.dup_group is not None else ""
        print(f"[{idx}] {dup}{item.path.name}")
        item.keep = prompt_yes_no("Keep this receipt?", default_yes=True)
        if item.keep:
            item.final_amount = prompt_amount("Amount (CNY)", item.predicted_amount)
        else:
            item.final_amount = None
        logger.info(
            "Review file=%s keep=%s predicted_amount=%s final_amount=%s",
            item.path.name,
            item.keep,
            item.predicted_amount,
            item.final_amount,
        )
        print()

    kept_items = [it for it in items if it.keep]
    total = sum((it.final_amount or Decimal("0.00")) for it in kept_items)
    logger.info("Selected %d/%d receipts total=%s", len(kept_items), len(items), total)

    try:
        export_pdf(items, args.output, max_dim=args.max_dim)
    except Exception as exc:
        print(f"Export failed: {exc}")
        logger.exception("Export failed output=%s", args.output)
        return 1

    print(f"Exported: {args.output}")
    print(f"总共{len(kept_items)}张，共{total.quantize(Decimal('0.01'))}元。")
    logger.info("Exported PDF %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
