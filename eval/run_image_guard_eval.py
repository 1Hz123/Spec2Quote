"""Evaluate the image acceptance gate: good scans accepted, bad scans rejected.

Replaces the old OpenCV OCR benchmark (that benchmark now lives with the
``opencv-preprocessor`` component). This script only asserts the contract the
main application promises:

- every upright, clean spec image in ``data/specs/*.png`` is accepted;
- every skewed/noisy scan and image-only PDF in ``data/eval/rejected/`` is
  rejected with the expected error code.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.parser.errors import DocumentRejectedError
from app.parser.pipeline import parse_document

SPECS_DIR = ROOT / "data" / "specs"
REJECTED_DIR = ROOT / "data" / "eval" / "rejected"
GT_PATH = ROOT / "data" / "eval" / "rejected_ground_truth.json"
RESULTS_DIR = ROOT / "eval" / "results"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gt_items: list[dict[str, Any]] = json.loads(GT_PATH.read_text(encoding="utf-8"))

    reject_rows: list[dict[str, Any]] = []
    rejected_correct = 0
    for item in gt_items:
        path = REJECTED_DIR / item["filename"]
        expected_code = item["expected_error"]
        t0 = time.perf_counter()
        try:
            parse_document(path)
        except DocumentRejectedError as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            ok = exc.code == expected_code
            rejected_correct += int(ok)
            reject_rows.append(
                {
                    "filename": item["filename"],
                    "expected_error": expected_code,
                    "actual_error": exc.code,
                    "correct": ok,
                    "latency_ms": round(elapsed, 1),
                    "message": str(exc),
                }
            )
        else:
            reject_rows.append(
                {
                    "filename": item["filename"],
                    "expected_error": expected_code,
                    "actual_error": None,
                    "correct": False,
                    "latency_ms": None,
                    "message": "accepted but should have been rejected",
                }
            )

    accept_rows: list[dict[str, Any]] = []
    accepted = 0
    image_paths = sorted(SPECS_DIR.glob("*.png"))
    for path in image_paths:
        t0 = time.perf_counter()
        try:
            chunks, image_doc = parse_document(path)
        except DocumentRejectedError as exc:
            accept_rows.append(
                {
                    "filename": path.name,
                    "accepted": False,
                    "error": f"{exc.code}: {exc}",
                }
            )
            continue
        elapsed = (time.perf_counter() - t0) * 1000.0
        assert image_doc is not None
        accepted += 1
        accept_rows.append(
            {
                "filename": path.name,
                "accepted": True,
                "detected_skew_deg": image_doc.detected_skew_deg,
                "text_chars": image_doc.text_chars,
                "chunk_count": len(chunks),
                "latency_ms": round(elapsed, 1),
            }
        )

    report = {
        "rejected_samples": len(gt_items),
        "rejected_correct": rejected_correct,
        "rejection_accuracy": round(rejected_correct / max(1, len(gt_items)), 4),
        "accepted_samples": len(image_paths),
        "accepted_correct": accepted,
        "acceptance_rate": round(accepted / max(1, len(image_paths)), 4),
        "max_skew_deg": max(
            (row["detected_skew_deg"] for row in accept_rows if row["accepted"]),
            default=0.0,
        ),
        "rejected": reject_rows,
        "accepted": accept_rows,
    }
    out = RESULTS_DIR / "image_guard_eval.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k not in {"rejected", "accepted"}}
    print(json.dumps(summary, indent=2))
    print(f"Saved detailed report to {out}")


if __name__ == "__main__":
    main()
