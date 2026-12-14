from pathlib import Path
from pypdf import PdfReader
from src.config import DOCUMENT_CATEGORIES


def load_txt_document(file_path: Path) -> list[dict]:
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [
        {
            "text": text,
            "metadata": {
                "source": file_path.name,
                "file_type": "txt",
                "category": DOCUMENT_CATEGORIES.get(file_path.name, "general"),
                "page": 1,
            },
        }
    ]


def load_pdf_document(file_path: Path) -> list[dict]:
    reader = PdfReader(str(file_path))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(
                {
                    "text": extracted,
                    "metadata": {
                        "source": file_path.name,
                        "file_type": "pdf",
                        "category": DOCUMENT_CATEGORIES.get(file_path.name, "general"),
                        "page": page_num,
                    },
                }
            )
    return pages


def load_all_documents(data_dir: Path) -> list[dict]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    records = []
    for file_path in sorted(data_dir.iterdir()):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext == ".txt":
            records.extend(load_txt_document(file_path))
        elif ext == ".pdf":
            records.extend(load_pdf_document(file_path))

    return records