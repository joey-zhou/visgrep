"""1-bit binary multi-vector mmap index and SQLite metadata store."""

from __future__ import annotations

import mmap
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INDEX_DIR_NAME = ".visgrep"
BINARY_FILE_NAME = "index.bin"
SQLITE_FILE_NAME = "meta.sqlite"
DEFAULT_EMBED_DIM = 128
SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class PageRecord:
    """Metadata row describing one indexed PDF page and its byte slice in `index.bin`."""

    page_id: int
    rel_path: str
    file_sha256: str
    page_num: int
    grid_h: int
    grid_w: int
    num_patches: int
    byte_offset: int
    byte_length: int


@dataclass(frozen=True)
class IndexStats:
    """Summary statistics displayed by `visgrep info`."""

    index_dir: Path
    model_id: str
    dim: int
    patch_budget: int
    num_files: int
    num_pages: int
    total_patches: int
    binary_bytes: int
    sqlite_bytes: int
    dead_bytes: int

    @property
    def bytes_per_page(self) -> float:
        return self.binary_bytes / self.num_pages if self.num_pages else 0.0

    @property
    def fp32_equivalent_bytes(self) -> int:
        return self.total_patches * self.dim * 4

    @property
    def compression_ratio(self) -> float:
        return self.fp32_equivalent_bytes / self.binary_bytes if self.binary_bytes else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "index_dir": str(self.index_dir),
            "model_id": self.model_id,
            "dim": self.dim,
            "patch_budget": self.patch_budget,
            "num_files": self.num_files,
            "num_pages": self.num_pages,
            "total_patches": self.total_patches,
            "binary_bytes": self.binary_bytes,
            "sqlite_bytes": self.sqlite_bytes,
            "dead_bytes": self.dead_bytes,
            "bytes_per_page": round(self.bytes_per_page, 1),
            "fp32_equivalent_bytes": self.fp32_equivalent_bytes,
            "compression_ratio": round(self.compression_ratio, 2),
        }


def pack_binary(vectors: np.ndarray) -> np.ndarray:
    """Pack float vectors `(N, D)` into 1-bit `uint8` array `(N, D // 8)`.

    Maps `x >= 0` to bit `1` (`+1`) and `x < 0` to bit `0` (`-1`) so bitwise
    Hamming distance `D - 2 * popcount(a ^ b)` equals exact binary sign dot product.
    """
    arr = np.asarray(vectors)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {arr.shape}")
    if arr.shape[1] == 0 or arr.shape[1] % 8 != 0:
        raise ValueError(f"Vector dim must be a positive multiple of 8, got {arr.shape[1]}")
    bits = (arr >= 0).astype(np.uint8)
    return np.packbits(bits, axis=-1, bitorder="big")


def unpack_signs(packed: np.ndarray) -> np.ndarray:
    """Unpack 1-bit `uint8` array `(N, D // 8)` back to `{-1, +1}` `int8` signs."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D packed array (N, D//8), got shape {arr.shape}")
    bits = np.unpackbits(arr, axis=-1, bitorder="big").astype(np.int8)
    return (bits * 2) - 1


class BinaryIndexStore:
    """Local `.visgrep/` store pairing `index.bin` (1-bit mmap) and `meta.sqlite`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.index_dir = self.root_dir / INDEX_DIR_NAME
        self.bin_path = self.index_dir / BINARY_FILE_NAME
        self.db_path = self.index_dir / SQLITE_FILE_NAME
        self._conn: sqlite3.Connection | None = None
        self._mm_file = None
        self._mm: mmap.mmap | None = None

    def exists(self) -> bool:
        return self.db_path.exists() and self.bin_path.exists()

    def open(self, create: bool = False) -> BinaryIndexStore:
        """Open SQLite metadata connection (creating `.visgrep/` when requested)."""
        if create:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if not self.bin_path.exists():
                self.bin_path.touch()
        elif not self.db_path.exists():
            raise FileNotFoundError(
                f"No visgrep index found in {self.index_dir}. Run `visgrep index` first."
            )

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        if create:
            self._init_schema()
        return self

    def close(self) -> None:
        """Close mmap views and SQLite connection (required before Windows file swap)."""
        self.release_mmap()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> BinaryIndexStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("BinaryIndexStore is not open. Call open() first.")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._require_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pages (
                page_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rel_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                page_num INTEGER NOT NULL,
                grid_h INTEGER NOT NULL,
                grid_w INTEGER NOT NULL,
                num_patches INTEGER NOT NULL,
                byte_offset INTEGER NOT NULL,
                byte_length INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_pages_active_file
                ON pages(active, rel_path, page_num);
            """
        )
        conn.commit()

    def set_meta(
        self, model_id: str, dim: int = DEFAULT_EMBED_DIM, patch_budget: int = 720
    ) -> None:
        conn = self._require_conn()
        rows = [
            ("schema_version", SCHEMA_VERSION),
            ("model_id", model_id),
            ("dim", str(dim)),
            ("patch_budget", str(patch_budget)),
            ("updated_at", str(int(time.time()))),
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            rows,
        )
        conn.commit()

    def get_meta(self) -> dict[str, str]:
        conn = self._require_conn()
        cur = conn.execute("SELECT key, value FROM meta")
        return {row["key"]: row["value"] for row in cur.fetchall()}

    @property
    def dim(self) -> int:
        return int(self.get_meta().get("dim", DEFAULT_EMBED_DIM))

    @property
    def model_id(self) -> str:
        return self.get_meta().get("model_id", "")

    def indexed_files(self) -> dict[str, str]:
        """Return `{rel_path: file_sha256}` for all currently active indexed documents."""
        conn = self._require_conn()
        cur = conn.execute(
            "SELECT rel_path, file_sha256 FROM pages WHERE active = 1 GROUP BY rel_path"
        )
        return {row["rel_path"]: row["file_sha256"] for row in cur.fetchall()}

    def list_active_pages(self) -> list[PageRecord]:
        """Return active page records ordered deterministically by byte_offset."""
        conn = self._require_conn()
        cur = conn.execute(
            """
            SELECT page_id, rel_path, file_sha256, page_num, grid_h, grid_w,
                   num_patches, byte_offset, byte_length
            FROM pages
            WHERE active = 1
            ORDER BY byte_offset ASC, page_id ASC
            """
        )
        return [
            PageRecord(
                page_id=row["page_id"],
                rel_path=row["rel_path"],
                file_sha256=row["file_sha256"],
                page_num=row["page_num"],
                grid_h=row["grid_h"],
                grid_w=row["grid_w"],
                num_patches=row["num_patches"],
                byte_offset=row["byte_offset"],
                byte_length=row["byte_length"],
            )
            for row in cur.fetchall()
        ]

    def mark_file_deleted(self, rel_path: str) -> int:
        """Logically delete all active pages belonging to `rel_path`."""
        conn = self._require_conn()
        cur = conn.execute(
            "UPDATE pages SET active = 0 WHERE rel_path = ? AND active = 1",
            (rel_path,),
        )
        conn.commit()
        return cur.rowcount

    def upsert_file_pages(
        self,
        rel_path: str,
        file_sha256: str,
        pages: list[tuple[int, int, int, np.ndarray]],
    ) -> int:
        """Replace a file's pages by appending packed 1-bit vectors to `index.bin`.

        Each tuple in `pages` is `(page_num, grid_h, grid_w, packed_uint8)` where
        `packed_uint8` has shape `(num_patches, dim // 8)`.
        """
        conn = self._require_conn()
        self.release_mmap()

        dim = self.dim
        row_bytes = dim // 8
        records_to_insert: list[tuple[str, str, int, int, int, int, int, int]] = []

        with self.bin_path.open("ab") as fh:
            for page_num, grid_h, grid_w, packed in pages:
                arr = np.ascontiguousarray(packed, dtype=np.uint8)
                if arr.ndim != 2 or arr.shape[1] != row_bytes:
                    raise ValueError(f"Expected packed shape (N, {row_bytes}), got {arr.shape}")
                byte_offset = fh.tell()
                raw = arr.tobytes()
                fh.write(raw)
                records_to_insert.append(
                    (
                        rel_path,
                        file_sha256,
                        page_num,
                        grid_h,
                        grid_w,
                        int(arr.shape[0]),
                        byte_offset,
                        len(raw),
                    )
                )
            fh.flush()

        with conn:
            conn.execute(
                "UPDATE pages SET active = 0 WHERE rel_path = ? AND active = 1",
                (rel_path,),
            )
            conn.executemany(
                """
                INSERT INTO pages(
                    rel_path, file_sha256, page_num, grid_h, grid_w,
                    num_patches, byte_offset, byte_length, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                records_to_insert,
            )
        return len(records_to_insert)

    def compact(self) -> int:
        """Physically rewrite `index.bin` removing dead bytes and updating offsets.

        Returns the number of reclaimed bytes.
        """
        conn = self._require_conn()
        self.release_mmap()

        old_size = self.bin_path.stat().st_size if self.bin_path.exists() else 0
        active_pages = self.list_active_pages()
        tmp_path = self.index_dir / f"{BINARY_FILE_NAME}.tmp"
        updated_offsets: list[tuple[int, int]] = []

        with self.bin_path.open("rb") as src, tmp_path.open("wb") as dst:
            for rec in active_pages:
                src.seek(rec.byte_offset)
                payload = src.read(rec.byte_length)
                if len(payload) != rec.byte_length:
                    raise OSError(
                        f"Truncated binary index at offset {rec.byte_offset} for "
                        f"{rec.rel_path}:p{rec.page_num}"
                    )
                new_offset = dst.tell()
                dst.write(payload)
                updated_offsets.append((new_offset, rec.page_id))
            dst.flush()

        os.replace(tmp_path, self.bin_path)
        with conn:
            conn.execute("DELETE FROM pages WHERE active = 0")
            conn.executemany(
                "UPDATE pages SET byte_offset = ? WHERE page_id = ?",
                updated_offsets,
            )

        new_size = self.bin_path.stat().st_size
        return max(0, old_size - new_size)

    def release_mmap(self) -> None:
        """Release any open memory map on `index.bin`."""
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._mm_file is not None:
            self._mm_file.close()
            self._mm_file = None

    def _ensure_mmap(self) -> mmap.mmap:
        if self._mm is not None:
            return self._mm
        size = self.bin_path.stat().st_size
        if size == 0:
            raise ValueError("Binary index file is empty.")
        self._mm_file = self.bin_path.open("rb")
        self._mm = mmap.mmap(self._mm_file.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def read_page_packed(self, record: PageRecord) -> np.ndarray:
        """Zero-copy read of one page's packed 1-bit patch matrix `(num_patches, dim // 8)`."""
        mm = self._ensure_mmap()
        row_bytes = self.dim // 8
        view = np.frombuffer(
            mm,
            dtype=np.uint8,
            count=record.byte_length,
            offset=record.byte_offset,
        )
        return view.reshape(record.num_patches, row_bytes)

    def load_contiguous_view(
        self,
    ) -> tuple[list[PageRecord], np.ndarray, np.ndarray]:
        """Return `(pages, packed_all, page_starts)` backed by zero-copy mmap when compacted.

        If `index.bin` has dead gaps from uncompacted updates, slices are gathered
        into a contiguous array so search remains correct even before compaction.
        """
        pages = self.list_active_pages()
        row_bytes = self.dim // 8
        if not pages:
            return (
                [],
                np.empty((0, row_bytes), dtype=np.uint8),
                np.empty((0,), dtype=np.int64),
            )

        mm = self._ensure_mmap()
        expected_offset = 0
        contiguous = True
        total_patches = 0
        starts = np.empty(len(pages), dtype=np.int64)

        for idx, rec in enumerate(pages):
            starts[idx] = total_patches
            if rec.byte_offset != expected_offset:
                contiguous = False
            expected_offset += rec.byte_length
            total_patches += rec.num_patches

        if contiguous and expected_offset <= len(mm):
            packed_all = np.frombuffer(
                mm,
                dtype=np.uint8,
                count=expected_offset,
                offset=0,
            ).reshape(total_patches, row_bytes)
            return pages, packed_all, starts

        # Fallback when dead gaps exist: assemble active slices contiguously.
        packed_all = np.empty((total_patches, row_bytes), dtype=np.uint8)
        cursor = 0
        for rec in pages:
            page_arr = self.read_page_packed(rec)
            end = cursor + rec.num_patches
            packed_all[cursor:end] = page_arr
            cursor = end
        return pages, packed_all, starts

    def stats(self) -> IndexStats:
        """Collect storage footprint and compression metrics for `visgrep info`."""
        conn = self._require_conn()
        meta = self.get_meta()
        row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT CASE WHEN active = 1 THEN rel_path END) AS num_files,
                SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END) AS num_pages,
                SUM(CASE WHEN active = 1 THEN num_patches ELSE 0 END) AS total_patches,
                SUM(CASE WHEN active = 1 THEN byte_length ELSE 0 END) AS active_bytes
            FROM pages
            """
        ).fetchone()
        bin_bytes = self.bin_path.stat().st_size if self.bin_path.exists() else 0
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        active_bytes = int(row["active_bytes"] or 0)
        return IndexStats(
            index_dir=self.index_dir,
            model_id=meta.get("model_id", "unknown"),
            dim=int(meta.get("dim", DEFAULT_EMBED_DIM)),
            patch_budget=int(meta.get("patch_budget", 720)),
            num_files=int(row["num_files"] or 0),
            num_pages=int(row["num_pages"] or 0),
            total_patches=int(row["total_patches"] or 0),
            binary_bytes=bin_bytes,
            sqlite_bytes=db_bytes,
            dead_bytes=max(0, bin_bytes - active_bytes),
        )
