from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "database"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "semantic_search_l23_multi"
TOP_K = 3

# Optional category mapping by filename (defaults to "general")
DOCUMENT_CATEGORIES = {
    "employee_handbook.txt": "hr",
    "employee_handbook.pdf": "hr",
    "it_security_policy.txt": "security",
    "benefits_guide.pdf": "benefits",
}