"""Loaders: turn files on disk into a list of page dicts."""
import unicodedata
from pathlib import Path

from pypdf import PdfReader


def load_pdfs(folder: Path) -> list[dict]:
    """Read every PDF in `folder`, one dict per page: {"text", "source", "page"}.

    "page" lets answers cite "file.pdf, p.7".
    NFKC turns Arabic presentation-form glyphs (e.g. U+FEDF) back into
    normal letters, so the text matches what users type.
    """
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        reader = PdfReader(path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = unicodedata.normalize("NFKC", text)
            if text.strip():
                pages.append({"text": text, "source": path.name, "page": page_number})
    return pages
