"""Turn a judge's uploaded .txt or .pdf file into plain text for the live feed.

The text then goes through the same Manipulation Guard as any other item, so a
poisoned PDF is quarantined exactly like a poisoned paste. Limits keep one
upload from slowing the shared demo down.
"""

from __future__ import annotations

import io
import logging

log = logging.getLogger(__name__)

#: Largest accepted upload, in megabytes (also enforced by the Streamlit widget).
MAX_UPLOAD_MB = 2
#: Only this many PDF pages are read.
MAX_PDF_PAGES = 20
#: Extracted text is cut to this many characters before review.
MAX_UPLOAD_CHARS = 20_000
ALLOWED_EXTENSIONS = (".txt", ".pdf")


class UploadError(ValueError):
    """The file cannot be used: wrong type, too large, unreadable or empty."""


def extract_upload_text(filename: str, data: bytes) -> str:
    """Plain text of an uploaded .txt or .pdf file, cut to ``MAX_UPLOAD_CHARS``.

    Raises ``UploadError`` with a message that can be shown to the user.
    """
    name = filename.lower()
    if not name.endswith(ALLOWED_EXTENSIONS):
        raise UploadError("Only .txt and .pdf files can be added.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    text = _pdf_text(data) if name.endswith(".pdf") else data.decode("utf-8", errors="replace")
    text = text.replace("\x00", "").strip()
    if not text:
        raise UploadError("No readable text was found in the file.")
    return text[:MAX_UPLOAD_CHARS]


def _pdf_text(data: bytes) -> str:
    """Text of the first ``MAX_PDF_PAGES`` pages, including text a reader cannot see (e.g. white-on-white)."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError("Password-protected PDFs cannot be read.")
        pages = [page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]]
    except UploadError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        log.info("Unreadable PDF upload: %s", exc)
        raise UploadError("The PDF could not be read.") from exc
    return "\n".join(pages)
