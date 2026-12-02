"""Lazy bridge to the standalone ``opencv-preprocessor`` package.

The main application deliberately has no OpenCV / RapidOCR dependency: image
handling lives in ``D:\\AIproject\\opencv-preprocessor`` and is imported only when
an image actually arrives. If the component is missing, images are rejected
instead of half-processed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.parser.errors import DocumentRejectedError

COMPONENT_INSTALL_HINT = r"pip install -e D:\AIproject\opencv-preprocessor"


@dataclass(frozen=True)
class ImageDocument:
    """Normalized result of image validation + OCR (OpenCV types never cross over)."""

    markdown: str
    detected_skew_deg: float
    width: int
    height: int
    before_png: bytes
    after_png: bytes
    text_chars: int


def extract_image_document(file_path: str | Path) -> ImageDocument:
    """Validate and OCR one image via the external component.

    Raises:
        DocumentRejectedError: component missing, or image rejected as
            corrupt / skewed / empty (code ``image_error``).
    """
    try:
        from opencv_preprocessor import ImageRejectedError, process_image
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise DocumentRejectedError(
            "image_error",
            f"图片解析组件未安装，无法读取图片。请先执行：{COMPONENT_INSTALL_HINT}",
        ) from exc

    try:
        result = process_image(
            file_path,
            max_skew_deg=get_settings().image_max_skew_deg,
        )
    except ImageRejectedError as exc:
        raise DocumentRejectedError("image_error", f"图片校验未通过：{exc}") from exc

    return ImageDocument(
        markdown=result.markdown,
        detected_skew_deg=result.detected_skew_deg,
        width=result.width,
        height=result.height,
        before_png=result.before_png,
        after_png=result.after_png,
        text_chars=result.text_chars,
    )
