"""Typed document-rejection errors shared by the parsing layer and the API."""

from __future__ import annotations


class DocumentRejectedError(ValueError):
    """Raised when an input document is not acceptable for ingestion.

    ``code`` is stable and machine readable:

    - ``image_error``  : image is corrupt, skewed, too small/large, or has no text
    - ``scanned_pdf``  : PDF page has no text layer (image-only scan)
    - ``unsupported``  : extension/encoding/PDF structure not supported
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
