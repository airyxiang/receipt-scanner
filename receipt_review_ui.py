#!/usr/bin/env python3
"""
Tkinter UI to review scanned receipts.

Design goal: show the main window immediately, then run the existing CLI
processor (receipt_review.py) in a background subprocess to OCR/deduplicate,
and finally populate the UI for review and export.
"""

from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(f"tkinter is required for the UI: {exc}") from exc

from receipt_review import (
    ReceiptItem,
    export_pdf,
    pillow_available,
)

try:
    from PIL import Image, ImageOps, ImageTk
except ModuleNotFoundError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    ImageTk = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ProcessingResult:
    ok: bool
    items: list[ReceiptItem]
    duplicates: list[list[int]]
    error: str | None
    elapsed_sec: float


@dataclass(frozen=True)
class RenderResult:
    task_id: int
    index: int
    image: "Image.Image | None"
    error: str | None


def setup_logging(log_level: str, log_file: Path | None) -> logging.Logger:
    logger = logging.getLogger("receipt_review_ui")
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


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _parse_money(raw: str) -> Decimal | None:
    text = raw.strip()
    if text == "":
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if value < 0:
        return None
    return _quantize_money(value)


class ReceiptReviewApp:
    STATE_FILENAME = "receipt_review_state.json"

    def __init__(
        self,
        root: tk.Tk,
        directory: Path,
        lang: str,
        near_dups: bool,
        dup_threshold: int,
        max_dim: int,
        no_ocr: bool,
        cli_log_file: Path,
        cli_log_level: str,
        ocr_engine: str,
    ) -> None:
        self.root = root
        self.directory = directory
        self.lang = lang
        self.near_dups = near_dups
        self.dup_threshold = dup_threshold
        self.max_dim = max_dim
        self.no_ocr = no_ocr
        self.cli_log_file = cli_log_file
        self.cli_log_level = cli_log_level
        self.ocr_engine = ocr_engine
        self.logger = logging.getLogger("receipt_review_ui")

        self.items: list[ReceiptItem] = []
        self.current_index: int = 0
        self._suppress_tree_select: bool = False

        self._processing_queue: queue.Queue[ProcessingResult] = queue.Queue()
        self._processing_thread: threading.Thread | None = None

        self._image_photo: ImageTk.PhotoImage | None = None
        self._canvas_image_id: int | None = None
        self._thumbnail_cache: dict[int, ImageTk.PhotoImage] = {}
        self._thumbnail_cache_order: list[int] = []
        self._render_queue: queue.Queue[RenderResult] = queue.Queue()
        self._render_request_queue: queue.Queue[tuple[int, int, Path, int, int]] = queue.Queue()
        self._render_task_id: int = 0
        self._resize_after_id: str | None = None

        self._build_ui()
        self._set_status("Select a folder to begin.")
        self._set_controls_enabled(False)
        self.root.after(0, self._poll_processing_queue)
        self.root.after(0, self._poll_render_queue)
        threading.Thread(target=self._render_worker_loop, daemon=True).start()

        self.root.after(0, self._stabilize_window_geometry)

    def _build_ui(self) -> None:
        self.root.title("Receipt Review")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)

        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        container = ttk.Frame(self.root, padding=10)
        container.grid(row=0, column=0, sticky="nsew")
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=3)

        left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        right = ttk.Frame(container)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        toolbar = ttk.Frame(left)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.btn_select_dir = ttk.Button(
            toolbar, text="Select Folder", command=self._select_folder
        )
        self.btn_select_dir.grid(row=0, column=0, padx=(0, 8))

        self.btn_process = ttk.Button(toolbar, text="Process", command=self._start_processing)
        self.btn_process.grid(row=0, column=1, padx=(0, 8))

        self.btn_fit = ttk.Button(toolbar, text="Fit Preview", command=self._fit_preview)
        self.btn_fit.grid(row=0, column=2, padx=(0, 8))

        self.btn_confirm = ttk.Button(toolbar, text="Confirm", command=self._confirm_review)
        self.btn_confirm.grid(row=0, column=3, padx=(0, 8))

        self.btn_export = ttk.Button(toolbar, text="Export PDF", command=self._export_pdf)
        self.btn_export.grid(row=0, column=4, padx=(0, 8))

        self.dir_var = tk.StringVar(value=str(self.directory))
        dir_label = ttk.Label(left, textvariable=self.dir_var)
        dir_label.grid(row=4, column=0, sticky="ew", pady=(6, 0))

        self.status_var = tk.StringVar(value="")
        status = ttk.Label(left, textvariable=self.status_var)
        status.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        self.progress = ttk.Progressbar(left, mode="indeterminate")
        self.progress.grid(row=3, column=0, sticky="ew", pady=(6, 0))

        columns = ("keep", "file", "pred", "final", "dup")
        self.tree = ttk.Treeview(left, columns=columns, show="headings", selectmode="browse")
        self.tree.heading("keep", text="Keep")
        self.tree.heading("file", text="File")
        self.tree.heading("pred", text="Predicted")
        self.tree.heading("final", text="Final")
        self.tree.heading("dup", text="Dup")

        self.tree.column("keep", width=60, anchor="center")
        self.tree.column("file", width=220, anchor="w", stretch=False)
        self.tree.column("pred", width=100, anchor="e", stretch=False)
        self.tree.column("final", width=100, anchor="e", stretch=False)
        self.tree.column("dup", width=60, anchor="center", stretch=False)
        self.tree.column("keep", width=60, anchor="center", stretch=False)

        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.grid(row=1, column=0, sticky="nsew")
        scrollbar.grid(row=1, column=1, sticky="ns")

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.canvas = tk.Canvas(right, background="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        # Avoid rendering on resize events to prevent flicker; user can click "Fit Preview".

        editor = ttk.Frame(right, padding=(0, 10, 0, 0))
        editor.grid(row=1, column=0, sticky="ew")
        editor.columnconfigure(1, weight=1)

        self.file_var = tk.StringVar(value="")
        self.pred_var = tk.StringVar(value="")
        self.keep_var = tk.BooleanVar(value=True)
        self.amount_var = tk.StringVar(value="")
        self.total_var = tk.StringVar(value="")

        ttk.Label(editor, text="File:").grid(row=0, column=0, sticky="w")
        ttk.Label(editor, textvariable=self.file_var).grid(row=0, column=1, sticky="w")

        ttk.Label(editor, text="Predicted:").grid(row=1, column=0, sticky="w")
        ttk.Label(editor, textvariable=self.pred_var).grid(row=1, column=1, sticky="w")

        ttk.Label(editor, text="Final (CNY):").grid(row=2, column=0, sticky="w")
        self.amount_entry = ttk.Entry(editor, textvariable=self.amount_var, width=20)
        self.amount_entry.grid(row=2, column=1, sticky="w")
        self.amount_entry.bind("<FocusOut>", lambda _e: self._apply_current_edits())
        self.amount_entry.bind("<Return>", lambda _e: self._apply_current_edits())

        self.keep_check = ttk.Checkbutton(
            editor, text="Keep", variable=self.keep_var, command=self._on_keep_toggle
        )
        self.keep_check.grid(row=3, column=1, sticky="w", pady=(6, 0))

        nav = ttk.Frame(editor)
        nav.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        ttk.Button(nav, text="Prev", command=self._prev).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(nav, text="Next", command=self._next).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(nav, text="Use Predicted", command=self._use_predicted).grid(row=0, column=2)

        ttk.Label(editor, textvariable=self.total_var).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(10, 0)
        )

        self._resize_after_id = None

    def _stabilize_window_geometry(self) -> None:
        self.root.update_idletasks()
        min_w = max(self.root.winfo_width(), 900)
        min_h = max(self.root.winfo_height(), 600)
        self.root.minsize(min_w, min_h)

    def _fit_preview(self) -> None:
        self._thumbnail_cache.clear()
        self._thumbnail_cache_order.clear()
        self._render_current_image()

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = ["!disabled"] if enabled else ["disabled"]
        self.btn_export.state(state)
        self.btn_fit.state(state)
        self.btn_confirm.state(state)
        self.amount_entry.state(state)
        self.keep_check.state(state)

    def _state_path(self) -> Path:
        return self.directory / self.STATE_FILENAME

    def _compute_corrected(self, item: ReceiptItem) -> bool:
        if item.final_amount is None:
            return False
        if item.predicted_amount is None:
            return True
        return item.final_amount != item.predicted_amount

    def _load_state_payload(self) -> dict[str, Any] | None:
        path = self._state_path()
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.logger.warning("Failed to read state file %s: %s", path, exc)
            return None
        if not isinstance(payload, dict):
            self.logger.warning("Invalid state file (not a dict): %s", path)
            return None
        return payload

    def _apply_state_to_items(self, payload: dict[str, Any] | None) -> int:
        if payload is None:
            return 0
        items = payload.get("items")
        if not isinstance(items, list):
            return 0

        by_filename: dict[str, dict[str, Any]] = {}
        for obj in items:
            if not isinstance(obj, dict):
                continue
            filename = obj.get("filename")
            if isinstance(filename, str) and filename:
                by_filename[filename] = obj

        applied = 0
        for item in self.items:
            obj = by_filename.get(item.path.name)
            if obj is None:
                continue
            keep = obj.get("keep")
            if isinstance(keep, bool):
                item.keep = keep
            final_raw = obj.get("final_amount")
            if isinstance(final_raw, str):
                try:
                    item.final_amount = _quantize_money(Decimal(final_raw))
                except InvalidOperation:
                    item.final_amount = None
            elif final_raw is None:
                item.final_amount = None
            applied += 1
        return applied

    def _save_state(self) -> tuple[Path, int, Decimal, int]:
        kept, total = self._validate_before_export()
        corrected_count = sum(1 for it in kept if self._compute_corrected(it))

        payload: dict[str, Any] = {
            "version": 1,
            "dir": str(self.directory),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": {
                "kept_count": len(kept),
                "total_amount": str(total),
                "corrected_count": corrected_count,
            },
            "items": [
                {
                    "filename": it.path.name,
                    "keep": it.keep,
                    "predicted_amount": (
                        None if it.predicted_amount is None else str(it.predicted_amount)
                    ),
                    "final_amount": None if it.final_amount is None else str(it.final_amount),
                    "corrected": self._compute_corrected(it),
                }
                for it in self.items
            ],
        }

        path = self._state_path()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path, len(kept), total, corrected_count

    def _select_folder(self) -> None:
        if self._processing_thread is not None and self._processing_thread.is_alive():
            messagebox.showinfo("Busy", "Processing is running. Please wait for it to finish.")
            return

        chosen = filedialog.askdirectory(
            title="Select receipt folder",
            initialdir=str(self.directory),
            mustexist=True,
        )
        if not chosen:
            return

        self.directory = Path(chosen)
        self.dir_var.set(str(self.directory))
        self.logger.info("Selected folder: %s", self.directory)
        self._reset_view()
        self._set_status("Folder selected. Processing...")
        self._start_processing()

    def _reset_view(self) -> None:
        self.items = []
        self.current_index = 0
        self._thumbnail_cache.clear()
        self._thumbnail_cache_order.clear()
        self._render_task_id += 1
        self._suppress_tree_select = False
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        self._clear_canvas("No image")
        self.file_var.set("")
        self.pred_var.set("")
        self.amount_var.set("")
        self.keep_var.set(True)
        self.total_var.set("")

    def _start_processing(self) -> None:
        if not pillow_available():
            messagebox.showerror(
                "Missing dependency",
                "Missing dependency: Pillow.\nInstall with: python -m pip install -r requirements.txt",
            )
            self.logger.error("Missing dependency: Pillow")
            return

        if self._processing_thread is not None and self._processing_thread.is_alive():
            self._set_status("Processing already running...")
            return

        self._set_controls_enabled(False)
        self.btn_process.state(["disabled"])
        self.progress.start(10)
        self._set_status("Processing receipts (OCR + duplicates)...")
        self.logger.info("Processing started (dir=%s)", self.directory)

        def worker() -> None:
            start = time.monotonic()
            cli_script = Path(__file__).with_name("receipt_review.py")
            cmd = [
                sys.executable,
                str(cli_script),
                "--dir",
                str(self.directory),
                "--ocr-engine",
                self.ocr_engine,
                "--lang",
                self.lang,
                "--dup-threshold",
                str(self.dup_threshold),
                "--batch",
                "--json",
                "--log-level",
                self.cli_log_level,
                "--log-file",
                str(self.cli_log_file),
            ]
            if self.no_ocr:
                cmd.append("--no-ocr")
            if self.near_dups:
                cmd.append("--near-dups")

            self.logger.debug("Running CLI: %s", " ".join(cmd))
            completed = subprocess.run(
                cmd,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            elapsed = time.monotonic() - start

            if completed.returncode != 0:
                err = completed.stderr.strip() or completed.stdout.strip() or "CLI processing failed"
                self.logger.error(
                    "CLI failed rc=%d elapsed=%.2fs stderr=%s",
                    completed.returncode,
                    elapsed,
                    (completed.stderr or "").strip()[:2000],
                )
                self._processing_queue.put(
                    ProcessingResult(
                        ok=False,
                        items=[],
                        duplicates=[],
                        error=err,
                        elapsed_sec=elapsed,
                    )
                )
                return

            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                self.logger.error(
                    "Invalid JSON from CLI (elapsed=%.2fs): %s",
                    elapsed,
                    (completed.stdout or "").strip()[:2000],
                )
                self._processing_queue.put(
                    ProcessingResult(
                        ok=False,
                        items=[],
                        duplicates=[],
                        error=f"Invalid JSON from CLI: {exc}",
                        elapsed_sec=elapsed,
                    )
                )
                return

            items: list[ReceiptItem] = []
            for obj in payload.get("items", []):
                path = Path(obj["path"])
                predicted_raw = obj.get("predicted_amount")
                predicted = None
                if predicted_raw is not None:
                    try:
                        predicted = Decimal(predicted_raw)
                    except InvalidOperation:
                        predicted = None
                item = ReceiptItem(path=path, predicted_amount=predicted)
                item.final_amount = predicted
                item.keep = True
                item.dup_group = obj.get("dup_group")
                items.append(item)

            duplicates = payload.get("duplicates", [])
            self.logger.info(
                "CLI processed count=%d elapsed=%.2fs",
                len(items),
                elapsed,
            )
            self._processing_queue.put(
                ProcessingResult(
                    ok=True,
                    items=items,
                    duplicates=duplicates,
                    error=None,
                    elapsed_sec=elapsed,
                )
            )

        self._processing_thread = threading.Thread(target=worker, daemon=True)
        self._processing_thread.start()

    def _poll_processing_queue(self) -> None:
        try:
            result = self._processing_queue.get_nowait()
        except queue.Empty:
            self.root.after(200, self._poll_processing_queue)
            return

        self.progress.stop()
        self.btn_process.state(["!disabled"])

        if not result.ok:
            self._set_status(f"Processing failed ({result.elapsed_sec:.1f}s).")
            self.logger.error("Processing failed: %s", result.error)
            messagebox.showerror(
                "Processing failed",
                f"{result.error}\n\nSee CLI log: {self.cli_log_file}",
            )
            self.root.after(200, self._poll_processing_queue)
            return

        try:
            self.items = result.items
            self.current_index = 0
            self._thumbnail_cache.clear()
            self._thumbnail_cache_order.clear()
            self._render_task_id += 1
            self._suppress_tree_select = False
            payload = self._load_state_payload()
            applied = self._apply_state_to_items(payload)
            self._refresh_all()
            self._set_controls_enabled(True)
        except Exception as exc:  # noqa: BLE001 - defensive UI boundary
            self._set_status("UI update failed.")
            self.logger.exception("UI update failed after processing")
            messagebox.showerror("UI update failed", str(exc))
            self.root.after(200, self._poll_processing_queue)
            return

        dup_count = sum(1 for it in self.items if it.dup_group is not None)
        self._set_status(
            f"Processed {len(self.items)} receipts in {result.elapsed_sec:.1f}s "
            f"(dup tagged: {dup_count})."
        )
        if applied:
            self.logger.info("Applied saved state to %d receipts", applied)
        self.logger.info(
            "Processing done count=%d elapsed=%.2fs", len(self.items), result.elapsed_sec
        )
        self.root.after(200, self._poll_processing_queue)

    def _rebuild_tree(self) -> None:
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        for idx, item in enumerate(self.items):
            keep = "Y" if item.keep else "N"
            pred = "" if item.predicted_amount is None else str(item.predicted_amount)
            final = "" if item.final_amount is None else str(item.final_amount)
            dup = "" if item.dup_group is None else str(item.dup_group + 1)
            self.tree.insert("", "end", iid=str(idx), values=(keep, item.path.name, pred, final, dup))
        self._refresh_totals()

    def _select_index(self, index: int) -> None:
        if not self.items:
            return
        index = max(0, min(index, len(self.items) - 1))
        self.current_index = index
        index_iid = str(index)
        current_selection = self.tree.selection()
        try:
            self._suppress_tree_select = True
            if not current_selection or current_selection[0] != index_iid:
                self.tree.selection_set(index_iid)
            self.tree.see(index_iid)
        finally:
            self._suppress_tree_select = False
        self._load_current_to_editor()
        self._request_render(index)

    def _on_tree_select(self, _event: object) -> None:
        if self._suppress_tree_select:
            return
        selection = self.tree.selection()
        if not selection:
            return
        try:
            index = int(selection[0])
        except ValueError:
            return
        self._apply_current_edits()
        self._select_index(index)

    def _load_current_to_editor(self) -> None:
        item = self.items[self.current_index]
        self.file_var.set(item.path.name)
        self.pred_var.set("" if item.predicted_amount is None else str(item.predicted_amount))
        self.keep_var.set(item.keep)
        self.amount_var.set("" if item.final_amount is None else str(item.final_amount))

    def _apply_current_edits(self) -> None:
        if not self.items:
            return
        item = self.items[self.current_index]
        item.keep = bool(self.keep_var.get())
        parsed = _parse_money(self.amount_var.get())
        if parsed is None and self.amount_var.get().strip() != "":
            messagebox.showerror("Invalid amount", "请输入合法金额，如 12.34")
            self.amount_var.set("" if item.final_amount is None else str(item.final_amount))
            return
        item.final_amount = parsed
        self._update_tree_row(self.current_index)
        self._refresh_totals()

    def _update_tree_row(self, index: int) -> None:
        item = self.items[index]
        keep = "Y" if item.keep else "N"
        pred = "" if item.predicted_amount is None else str(item.predicted_amount)
        final = "" if item.final_amount is None else str(item.final_amount)
        dup = "" if item.dup_group is None else str(item.dup_group + 1)
        self.tree.item(str(index), values=(keep, item.path.name, pred, final, dup))

    def _render_current_image(self) -> None:
        self._request_render(self.current_index)

    def _clear_canvas(self, message: str) -> None:
        self.canvas.delete("all")
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self.canvas.create_text(
            width // 2,
            height // 2,
            text=message,
            fill="#dddddd",
            font=("Helvetica", 14),
            anchor="center",
        )
        self._canvas_image_id = None

    def _show_photo_on_canvas(self, photo: ImageTk.PhotoImage) -> None:
        self.canvas.delete("all")
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self._canvas_image_id = self.canvas.create_image(
            width // 2,
            height // 2,
            image=photo,
            anchor="center",
        )

    def _request_render(self, index: int) -> None:
        if not self.items:
            return

        cached = self._thumbnail_cache.get(index)
        if cached is not None:
            self._image_photo = cached
            self._show_photo_on_canvas(self._image_photo)
            return

        self._render_task_id += 1
        task_id = self._render_task_id
        path = self.items[index].path

        self._clear_canvas("Loading image...")

        max_w = max(self.canvas.winfo_width() - 20, 200)
        max_h = max(self.canvas.winfo_height() - 20, 200)
        if max_w <= 210 or max_h <= 210:
            self.root.after(120, lambda: self._request_render(index))
            return
        self._render_request_queue.put((task_id, index, path, max_w, max_h))

    def _render_worker_loop(self) -> None:
        while True:
            task_id, index, path, max_w, max_h = self._render_request_queue.get()
            try:
                while True:
                    task_id, index, path, max_w, max_h = self._render_request_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                with Image.open(path) as img:
                    try:
                        img.draft("RGB", (max_w, max_h))
                    except Exception:
                        pass
                    img = ImageOps.exif_transpose(img)
                    img = img.convert("RGB")
                    img.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)
                    result_img = img.copy()
                self._render_queue.put(
                    RenderResult(task_id=task_id, index=index, image=result_img, error=None)
                )
            except Exception as exc:  # noqa: BLE001 - boundary around image decode
                self._render_queue.put(
                    RenderResult(task_id=task_id, index=index, image=None, error=str(exc))
                )

    def _poll_render_queue(self) -> None:
        deadline = time.monotonic() + 0.02
        try:
            while True:
                if time.monotonic() >= deadline:
                    break
                result = self._render_queue.get_nowait()
                if result.task_id != self._render_task_id:
                    continue
                if result.error is not None:
                    self.logger.warning(
                        "Render failed index=%d file=%s error=%s",
                        result.index,
                        self.items[result.index].path.name if self.items else "?",
                        result.error,
                    )
                    self._clear_canvas(f"Render failed: {result.error}")
                    continue
                if result.image is None:
                    self._clear_canvas("Render failed.")
                    continue

                photo = ImageTk.PhotoImage(result.image)
                self._image_photo = photo
                self._show_photo_on_canvas(self._image_photo)
                self._cache_thumbnail(result.index, photo)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_render_queue)

    def _cache_thumbnail(self, index: int, photo: ImageTk.PhotoImage) -> None:
        self._thumbnail_cache[index] = photo
        if index in self._thumbnail_cache_order:
            self._thumbnail_cache_order.remove(index)
        self._thumbnail_cache_order.append(index)
        while len(self._thumbnail_cache_order) > 12:
            oldest = self._thumbnail_cache_order.pop(0)
            self._thumbnail_cache.pop(oldest, None)

    def _refresh_totals(self) -> None:
        kept = [it for it in self.items if it.keep]
        missing = [it for it in kept if it.final_amount is None]
        total = sum((it.final_amount or Decimal("0.00")) for it in kept)
        text = f"Kept: {len(kept)}/{len(self.items)} | Total: {total.quantize(Decimal('0.01'))} CNY"
        if missing:
            text += f" | Missing amounts: {len(missing)}"
        self.total_var.set(text)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _prev(self) -> None:
        self._apply_current_edits()
        self._select_index(self.current_index - 1)

    def _next(self) -> None:
        self._apply_current_edits()
        self._select_index(self.current_index + 1)

    def _use_predicted(self) -> None:
        item = self.items[self.current_index]
        if item.predicted_amount is None:
            messagebox.showinfo("No predicted amount", "当前小票没有 OCR 预测金额。")
            return
        item.final_amount = item.predicted_amount
        self.amount_var.set(str(item.final_amount))
        self._update_tree_row(self.current_index)
        self._refresh_totals()

    def _on_keep_toggle(self) -> None:
        self._apply_current_edits()

    def _validate_before_export(self) -> tuple[list[ReceiptItem], Decimal]:
        self._apply_current_edits()
        kept = [it for it in self.items if it.keep]
        missing = [it for it in kept if it.final_amount is None]
        if missing:
            names = "\n".join(it.path.name for it in missing[:12])
            suffix = "" if len(missing) <= 12 else "\n..."
            raise ValueError(f"Missing amounts for {len(missing)} receipts:\n{names}{suffix}")
        total = sum((it.final_amount or Decimal("0.00")) for it in kept)
        return kept, _quantize_money(total)

    def _export_pdf(self) -> None:
        try:
            kept, total = self._validate_before_export()
        except ValueError as exc:
            messagebox.showerror("Cannot export", str(exc))
            self.logger.warning("Export blocked: %s", exc)
            return

        output_path_str = filedialog.asksaveasfilename(
            title="Save PDF",
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile="receipts.pdf",
        )
        if not output_path_str:
            return
        output_path = Path(output_path_str)

        try:
            export_pdf(self.items, output_path, max_dim=self.max_dim)
        except Exception as exc:  # noqa: BLE001 - boundary around file I/O
            messagebox.showerror("Export failed", str(exc))
            self.logger.exception("Export failed output=%s", output_path)
            return

        message = f"Exported: {output_path}\n总共{len(kept)}张，共{total}元。"
        self.logger.info("Exported PDF %s kept=%d total=%s", output_path, len(kept), total)
        messagebox.showinfo("Done", message)

    def _confirm_review(self) -> None:
        try:
            path, kept_count, total, corrected_count = self._save_state()
        except ValueError as exc:
            messagebox.showerror("Cannot confirm", str(exc))
            self.logger.warning("Confirm blocked: %s", exc)
            return
        except OSError as exc:
            messagebox.showerror("Confirm failed", str(exc))
            self.logger.exception("Failed to write state file")
            return

        self._set_status(f"Saved review state: {path.name}")
        self.logger.info(
            "Saved state file %s kept=%d total=%s corrected=%d",
            path,
            kept_count,
            total,
            corrected_count,
        )
        messagebox.showinfo(
            "Confirmed",
            f"Saved: {path}\n有效{kept_count}张，共{total}元。\n修正{corrected_count}张。",
        )

    def _refresh_all(self) -> None:
        self.logger.debug("Refreshing tree for %d items", len(self.items))
        self._rebuild_tree()
        if self.items:
            self._select_index(0)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Receipt review UI (Tkinter).")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path.cwd(),
        help="Directory to scan for receipt images (default: current directory).",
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
        help="OCR engine used by CLI subprocess (default: rapidocr).",
    )
    parser.add_argument(
        "--near-dups",
        action="store_true",
        help="Detect near-duplicates via perceptual hash (more sensitive).",
    )
    parser.add_argument(
        "--dup-threshold",
        type=int,
        default=6,
        help="dHash Hamming distance threshold for duplicates (default: 6).",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=2200,
        help="Max pixel dimension when exporting to PDF (default: 2200).",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip OCR (faster, but amounts will be empty unless manually filled).",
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
        default=Path("receipt_review_ui.log"),
        help="Log file path (default: receipt_review_ui.log).",
    )
    parser.add_argument(
        "--cli-log-file",
        type=Path,
        default=Path("receipt_review_cli.log"),
        help="CLI processor log file path (default: receipt_review_cli.log).",
    )
    parser.add_argument(
        "--cli-log-level",
        type=str,
        default="INFO",
        help="CLI processor log level (default: INFO).",
    )
    args = parser.parse_args(argv)

    setup_logging(args.log_level, args.log_file)

    if Image is None or ImageOps is None or ImageTk is None:
        print(
            "Missing dependency: Pillow.\n"
            "Install with: python -m pip install -r requirements.txt"
        )
        return 1

    root = tk.Tk()
    ReceiptReviewApp(
        root=root,
        directory=args.dir,
        lang=args.lang,
        near_dups=args.near_dups,
        dup_threshold=args.dup_threshold,
        max_dim=args.max_dim,
        no_ocr=args.no_ocr,
        cli_log_file=args.cli_log_file,
        cli_log_level=args.cli_log_level,
        ocr_engine=args.ocr_engine,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
