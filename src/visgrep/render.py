"""Zero-Poppler PDF & image page rasterizer and incremental file change scanner."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

DEFAULT_PATCH_BUDGET = 720
# Qwen3-VL / Qwen3.5 merges 2x2 patches of 16px, yielding a 32px spatial token stride.
DEFAULT_PATCH_STRIDE = 32
SKIP_DIR_NAMES = {".visgrep", ".git", ".venv", "venv", "__pycache__"}
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
SUPPORTED_EXTENSIONS = frozenset({".pdf", *SUPPORTED_IMAGE_EXTENSIONS})


@dataclass(frozen=True)
class FileEntry:
    """Discovered PDF file with normalized relative path and content digest."""

    rel_path: str
    abs_path: Path
    sha256: str


@dataclass(frozen=True)
class ChangePlan:
    """Incremental indexing delta between filesystem PDFs and stored metadata."""

    added: list[FileEntry]
    modified: list[FileEntry]
    unchanged: list[str]
    deleted: list[str]

    @property
    def to_index(self) -> list[FileEntry]:
        return [*self.added, *self.modified]

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)


@dataclass(frozen=True)
class RenderedPage:
    """Single rasterized PDF page sized to the configured visual patch budget."""

    page_num: int  # 1-based
    image: Image.Image
    grid_h: int
    grid_w: int


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest streaming in chunks to stay memory-flat."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_target_root(target: Path) -> Path:
    """Return the root directory that owns the `.visgrep` index for target."""
    resolved = target.resolve()
    if resolved.is_file():
        return resolved.parent
    return resolved


def is_image_file(path: Path) -> bool:
    """Return True if path has a supported standalone image extension."""
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_supported_file(path: Path) -> bool:
    """Return True if path is a supported PDF or standalone image."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _discover_by_extensions(
    target: Path,
    extensions: frozenset[str],
    label: str,
) -> tuple[Path, list[Path]]:
    resolved = target.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    if resolved.is_file():
        if resolved.suffix.lower() not in extensions:
            raise ValueError(f"Only {label} files are supported, got: {resolved.name}")
        return resolved.parent, [resolved]

    files: list[Path] = []
    for path in resolved.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        rel_parts = path.relative_to(resolved).parts[:-1]
        if any(part in SKIP_DIR_NAMES for part in rel_parts):
            continue
        files.append(path)
    files.sort(key=lambda p: p.relative_to(resolved).as_posix().lower())
    return resolved, files


def discover_pdfs(target: Path) -> tuple[Path, list[Path]]:
    """Discover PDF files from a single file or recursively inside a directory."""
    return _discover_by_extensions(target, frozenset({".pdf"}), "PDF")


def discover_documents(target: Path) -> tuple[Path, list[Path]]:
    """Discover PDF and image (PNG/JPG/JPEG/WebP) files recursively under target."""
    return _discover_by_extensions(
        target,
        SUPPORTED_EXTENSIONS,
        "PDF or image (.png, .jpg, .jpeg, .webp)",
    )


def plan_incremental_changes(
    root: Path,
    pdf_paths: Sequence[Path],
    indexed_files: Mapping[str, str],
) -> ChangePlan:
    """Compare discovered PDFs against stored `{rel_path: sha256}` metadata."""
    root_resolved = root.resolve()
    added: list[FileEntry] = []
    modified: list[FileEntry] = []
    unchanged: list[str] = []
    seen: set[str] = set()

    for pdf_path in pdf_paths:
        abs_path = pdf_path.resolve()
        rel_path = abs_path.relative_to(root_resolved).as_posix()
        seen.add(rel_path)
        sha = file_sha256(abs_path)
        old_sha = indexed_files.get(rel_path)
        if old_sha is None:
            added.append(FileEntry(rel_path=rel_path, abs_path=abs_path, sha256=sha))
        elif old_sha != sha:
            modified.append(FileEntry(rel_path=rel_path, abs_path=abs_path, sha256=sha))
        else:
            unchanged.append(rel_path)

    deleted = sorted(rel for rel in indexed_files if rel not in seen)
    return ChangePlan(added=added, modified=modified, unchanged=unchanged, deleted=deleted)


def compute_target_size(
    width_pt: float,
    height_pt: float,
    patch_budget: int = DEFAULT_PATCH_BUDGET,
    patch_stride: int = DEFAULT_PATCH_STRIDE,
) -> tuple[int, int, int, int]:
    """Compute `(pixel_w, pixel_h, grid_h, grid_w)` within `patch_budget`.

    Snaps output dimensions to multiples of `patch_stride` so visual patch counts
    stay bounded near `~720 patches/page` regardless of native PDF DPI.
    """
    if width_pt <= 0 or height_pt <= 0:
        raise ValueError(f"Page dimensions must be positive, got ({width_pt}, {height_pt})")
    if patch_budget < 1 or patch_stride < 1:
        raise ValueError("patch_budget and patch_stride must be positive integers")

    aspect = width_pt / height_pt
    # Search candidate grid widths around sqrt(budget * aspect) to stay under budget
    # while minimizing aspect distortion.
    ideal_w = math.sqrt(patch_budget * aspect)
    candidates: set[int] = set()
    for base in (math.floor(ideal_w), math.ceil(ideal_w)):
        for delta in (-2, -1, 0, 1, 2):
            w = max(1, min(patch_budget, base + delta))
            candidates.add(w)

    best_w = 1
    best_h = 1
    best_key: tuple[int, float, int] = (2, float("inf"), 0)
    for grid_w in candidates:
        grid_h = max(1, min(patch_budget // grid_w, round(grid_w / aspect)))
        while grid_w * grid_h > patch_budget and grid_h > 1:
            grid_h -= 1
        ratio_err = abs(math.log((grid_w / grid_h) / aspect))
        # Within 3% aspect tolerance, prefer highest patch utilization near patch_budget.
        if ratio_err <= 0.03:
            key = (0, 0.0, -(grid_w * grid_h))
        else:
            key = (1, round(ratio_err, 4), -(grid_w * grid_h))
        if key < best_key:
            best_key = key
            best_w = grid_w
            best_h = grid_h

    return best_w * patch_stride, best_h * patch_stride, best_h, best_w


def render_pdf_pages(
    pdf_path: Path,
    patch_budget: int = DEFAULT_PATCH_BUDGET,
    patch_stride: int = DEFAULT_PATCH_STRIDE,
) -> Iterator[RenderedPage]:
    """Rasterize every page of a PDF via PyPDFium2 sized to `patch_budget`."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                width_pt, height_pt = page.get_size()
                pixel_w, pixel_h, grid_h, grid_w = compute_target_size(
                    width_pt,
                    height_pt,
                    patch_budget=patch_budget,
                    patch_stride=patch_stride,
                )
                scale = max(pixel_w / width_pt, pixel_h / height_pt)
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
                if image.size != (pixel_w, pixel_h):
                    image = image.resize((pixel_w, pixel_h), Image.Resampling.LANCZOS)
                yield RenderedPage(
                    page_num=idx + 1,
                    image=image,
                    grid_h=grid_h,
                    grid_w=grid_w,
                )
            finally:
                page.close()
    finally:
        doc.close()


def _open_rgb_image(image_path: Path) -> Image.Image:
    """Open an image honoring EXIF orientation and compositing alpha onto white paper."""
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return img.convert("RGB")


def render_image_page(
    image_path: Path,
    patch_budget: int = DEFAULT_PATCH_BUDGET,
    patch_stride: int = DEFAULT_PATCH_STRIDE,
) -> RenderedPage:
    """Load and resize a single PNG/JPG/JPEG/WebP screenshot to `patch_budget`."""
    image = _open_rgb_image(image_path)
    pixel_w, pixel_h, grid_h, grid_w = compute_target_size(
        float(image.width),
        float(image.height),
        patch_budget=patch_budget,
        patch_stride=patch_stride,
    )
    if image.size != (pixel_w, pixel_h):
        image = image.resize((pixel_w, pixel_h), Image.Resampling.LANCZOS)
    return RenderedPage(page_num=1, image=image, grid_h=grid_h, grid_w=grid_w)


def render_document_pages(
    doc_path: Path,
    patch_budget: int = DEFAULT_PATCH_BUDGET,
    patch_stride: int = DEFAULT_PATCH_STRIDE,
) -> Iterator[RenderedPage]:
    """Rasterize a PDF or load a supported image as a stream of `RenderedPage` items."""
    if is_image_file(doc_path):
        yield render_image_page(doc_path, patch_budget=patch_budget, patch_stride=patch_stride)
        return
    yield from render_pdf_pages(doc_path, patch_budget=patch_budget, patch_stride=patch_stride)


def render_single_page(file_path: Path, page_num: int, max_side: int = 1600) -> Image.Image:
    """Render one 1-based PDF page (or page 1 of an image) at crisp preview resolution."""
    if page_num < 1:
        raise ValueError(f"page_num must be >= 1, got {page_num}")
    if is_image_file(file_path):
        if page_num != 1:
            raise IndexError(f"Page {page_num} out of range (1..1) in {file_path.name}")
        img = _open_rgb_image(file_path)
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return img
    doc = pdfium.PdfDocument(str(file_path))
    try:
        if page_num > len(doc):
            raise IndexError(f"Page {page_num} out of range (1..{len(doc)}) in {file_path.name}")
        page = doc[page_num - 1]
        try:
            width_pt, height_pt = page.get_size()
            scale = max_side / max(width_pt, height_pt)
            scale = max(0.35, min(scale, 4.0))
            bitmap = page.render(scale=scale)
            try:
                return bitmap.to_pil().convert("RGB")
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        doc.close()


def render_page_thumbnail(pdf_path: Path, page_num: int, max_side: int = 320) -> Image.Image:
    """Render a compact sidebar thumbnail PNG for the hit list."""
    return render_single_page(pdf_path, page_num, max_side=max_side)
