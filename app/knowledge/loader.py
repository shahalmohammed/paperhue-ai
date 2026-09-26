"""
Loads Paperhue's knowledge files from disk.

Put Markdown (.md, .mdx) or text (.txt) files in the `knowledge/` folder.
`paperhue.md` is treated as the company overview and always loaded first.
To add another source (a CMS, a database, PDFs...), add a loader function here.
"""

from pathlib import Path

from app.knowledge.models import Document

SUPPORTED_SUFFIXES = {".md", ".mdx", ".txt"}
OVERVIEW_FILE = "paperhue.md"


def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge folder not found: {directory.resolve()}")

    files = sorted(
        (p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES),
        key=lambda p: (p.name != OVERVIEW_FILE, str(p).lower()),
    )
    return [
        Document(source=path.relative_to(directory).as_posix(), content=path.read_text(encoding="utf-8"))
        for path in files
    ]
