"""Loaders: turn files on disk into a list of page dicts."""
import unicodedata
from pathlib import Path

import pymupdf


def load_pdfs(folder: Path) -> list[dict]:
    """Read every PDF in `folder`, one dict per page: {"text", "source", "page"}.

    "page" lets answers cite "file.pdf, p.7".
    PyMuPDF, not pypdf: pypdf glued Arabic words across line ends
    ("أكتوبرالإمارات"); PyMuPDF cut such long tokens from 66 to 6.
    NFKC turns Arabic presentation-form glyphs (e.g. U+FEDF) back into
    normal letters, so the text matches what users type.
    """
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        with pymupdf.open(path) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = unicodedata.normalize("NFKC", page.get_text())
                if text.strip():
                    pages.append({"text": text, "source": path.name, "page": page_number})
    return pages
