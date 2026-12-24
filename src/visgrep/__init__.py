"""visgrep — Zero-OCR local visual grep for scanned PDFs, charts, and slides."""

from visgrep.encoder import (
    DEFAULT_MODEL_ID,
    LicenseViolationError,
    ModelAccessError,
    VisualEncoder,
)
from visgrep.preview import project_patch_heatmap
from visgrep.search import SearchHit, SearchResponse, hamming_maxsim_page, search_index
from visgrep.store import BinaryIndexStore, pack_binary

__all__ = [
    "DEFAULT_MODEL_ID",
    "BinaryIndexStore",
    "LicenseViolationError",
    "ModelAccessError",
    "SearchHit",
    "SearchResponse",
    "VisualEncoder",
    "__version__",
    "hamming_maxsim_page",
    "pack_binary",
    "project_patch_heatmap",
    "search_index",
]
__version__ = "0.2.0"
