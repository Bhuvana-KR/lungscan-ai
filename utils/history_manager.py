"""Persistent SQLite storage for CT scan detection history and downloadable artifacts."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from config import HISTORY_DB_PATH, OUTPUTS_DIR
from models.inference import InferenceOutput


class HistoryManager:
    """Manage persistent detection history in SQLite + saved PNG/report files."""

    def __init__(self, db_path: Path = HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.originals_dir = OUTPUTS_DIR / "originals"
        self.annotated_dir = OUTPUTS_DIR / "annotated"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id TEXT UNIQUE NOT NULL,
                    filename TEXT NOT NULL,
                    source_format TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    analyzed_at TEXT NOT NULL,
                    num_detections INTEGER NOT NULL,
                    highest_confidence REAL NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    device_used TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    original_image_path TEXT NOT NULL,
                    annotated_image_path TEXT NOT NULL,
                    report_path TEXT DEFAULT ''
                )
                """
            )
            conn.commit()

    def save_record(
        self,
        filename: str,
        source_format: str,
        inference_output: InferenceOutput,
        report_path: str = "",
    ) -> dict[str, Any]:
        """Persist an inference run to disk and SQLite, returning the stored record."""
        now = datetime.now()
        scan_id = f"SCN-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        analyzed_at = now.strftime("%Y-%m-%d %H:%M:%S")

        orig_path = self.originals_dir / f"{scan_id}_orig.png"
        ann_path = self.annotated_dir / f"{scan_id}_annotated.png"
        if inference_output.original_png_bytes:
            orig_path.write_bytes(inference_output.original_png_bytes)
        if inference_output.annotated_png_bytes:
            ann_path.write_bytes(inference_output.annotated_png_bytes)

        status = (
            "Suspicious Region(s) Detected"
            if inference_output.num_detections > 0
            else "No Region Above Threshold"
        )
        det_dicts = [
            {
                "region_id": d.region_id,
                "label": d.label,
                "confidence": d.confidence,
                "bbox_xyxy": d.bbox_xyxy,
                "width_px": d.width_px,
                "height_px": d.height_px,
                "area_px": d.area_px,
                "center_xy": list(d.center_xy),
            }
            for d in inference_output.detections
        ]

        w, h = inference_output.image_size
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detection_history (
                    scan_id, filename, source_format, image_width, image_height,
                    analyzed_at, num_detections, highest_confidence, confidence_threshold,
                    processing_time_ms, device_used, status, detections_json,
                    original_image_path, annotated_image_path, report_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    filename,
                    source_format,
                    int(w),
                    int(h),
                    analyzed_at,
                    inference_output.num_detections,
                    round(float(inference_output.highest_confidence), 4),
                    round(float(inference_output.confidence_threshold), 4),
                    round(float(inference_output.processing_time_ms), 2),
                    inference_output.device_used,
                    status,
                    json.dumps(det_dicts),
                    str(orig_path),
                    str(ann_path),
                    str(report_path),
                ),
            )
            conn.commit()

        return self.get_record(scan_id) or {}

    def update_report_path(self, scan_id: str, report_path: str | Path) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE detection_history SET report_path = ? WHERE scan_id = ?",
                (str(report_path), scan_id),
            )
            conn.commit()

    def list_records(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent detection records newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["detections"] = json.loads(item.pop("detections_json", "[]"))
            results.append(item)
        return results

    def get_record(self, scan_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_history WHERE scan_id = ?", (scan_id,)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["detections"] = json.loads(item.pop("detections_json", "[]"))
        return item

    def get_summary_stats(self) -> dict[str, int]:
        """Return actual recorded totals for processed scans and detected regions."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    COALESCE(SUM(num_detections), 0) AS total_regions,
                    COALESCE(SUM(CASE WHEN num_detections > 0 THEN 1 ELSE 0 END), 0) AS scans_with_findings
                FROM detection_history
                """
            ).fetchone()
        return {
            "total_scans": int(row["total_scans"]),
            "total_regions": int(row["total_regions"]),
            "scans_with_findings": int(row["scans_with_findings"]),
        }

    def delete_record(self, scan_id: str) -> None:
        rec = self.get_record(scan_id)
        if rec:
            for key in ("original_image_path", "annotated_image_path", "report_path"):
                p_str = rec.get(key, "")
                if p_str:
                    p = Path(p_str)
                    if p.exists() and p.is_file():
                        p.unlink(missing_ok=True)
        with self._connect() as conn:
            conn.execute("DELETE FROM detection_history WHERE scan_id = ?", (scan_id,))
            conn.commit()
