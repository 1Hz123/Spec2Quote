"""Document parsing package: Markdown/TXT chunking, text PDFs, and an image gateway.

OpenCV/OCR no longer lives here: image handling is delegated to the standalone
``opencv-preprocessor`` package (see ``app/parser/image_gateway.py``).
"""

from app.parser.chunker import chunk_markdown_document, extract_structured_metadata
from app.parser.errors import DocumentRejectedError
from app.parser.image_gateway import ImageDocument, extract_image_document
from app.parser.pipeline import parse_directory, parse_document
from app.parser.schemas import ParsedChunk, TableBlock

__all__ = [
    "DocumentRejectedError",
    "ImageDocument",
    "ParsedChunk",
    "TableBlock",
    "chunk_markdown_document",
    "extract_image_document",
    "extract_structured_metadata",
    "parse_directory",
    "parse_document",
]
