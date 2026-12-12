from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from threading import RLock
from uuid import UUID

logger = logging.getLogger(__name__)


class DocumentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self._lock = RLock()

    @staticmethod
    def _normalize_id(document_id: str) -> str | None:
        try:
            return str(UUID(document_id))
        except (TypeError, ValueError, AttributeError):
            return None

    def _directory(self, document_id: str) -> Path | None:
        normalized = self._normalize_id(document_id)
        if normalized is None:
            return None
        return self.root / normalized

    @staticmethod
    def _metadata_path(directory: Path) -> Path:
        return directory / "metadata.json"

    @staticmethod
    def _write_json(path: Path, value) -> None:
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(value, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def create_documents(self, uploads: list, document_ids: list[str]) -> list[dict]:
        self.root.mkdir(parents=True, exist_ok=True)
        created = []
        with self._lock:
            for upload, document_id in zip(uploads, document_ids):
                directory = self.root / document_id
                directory.mkdir(exist_ok=False)
                try:
                    source_path = directory / f"source{upload.extension}"
                    source_path.write_bytes(upload.content)
                    metadata = {
                        "id": document_id,
                        "name": upload.name,
                        "size_bytes": len(upload.content),
                        "fragment_count": 0,
                        "status": "queued",
                        "error": None,
                    }
                    self._write_json(self._metadata_path(directory), metadata)
                    created.append(metadata)
                except Exception:
                    shutil.rmtree(directory, ignore_errors=True)
                    raise
        return created

    def _read_metadata(self, directory: Path) -> dict | None:
        metadata_path = self._metadata_path(directory)
        if not metadata_path.is_file():
            return None
        with metadata_path.open("r", encoding="utf-8") as metadata_file:
            return json.load(metadata_file)

    def get(self, document_id: str) -> dict | None:
        directory = self._directory(document_id)
        if directory is None:
            return None
        with self._lock:
            if not directory.is_dir():
                return None
            return self._read_metadata(directory)

    def list_documents(self) -> list[dict]:
        self.root.mkdir(parents=True, exist_ok=True)
        documents = []
        with self._lock:
            for directory in sorted(self.root.iterdir()):
                if not directory.is_dir() or self._normalize_id(directory.name) is None:
                    continue
                metadata = self._read_metadata(directory)
                if metadata is not None:
                    documents.append(metadata)
        return documents

    def read_source(self, document_id: str) -> bytes:
        directory = self._directory(document_id)
        if directory is None or not directory.is_dir():
            raise FileNotFoundError(document_id)
        source_paths = list(directory.glob("source.*"))
        if len(source_paths) != 1:
            raise FileNotFoundError(document_id)
        return source_paths[0].read_bytes()

    def update_status(
        self,
        document_id: str,
        status: str,
        error: str | None = None,
    ) -> bool:
        directory = self._directory(document_id)
        if directory is None:
            return False
        with self._lock:
            if not directory.is_dir():
                return False
            metadata = self._read_metadata(directory)
            if metadata is None:
                return False
            metadata["status"] = status
            metadata["error"] = error
            self._write_json(self._metadata_path(directory), metadata)
            return True

    def save_index(
        self,
        document_id: str,
        fragments: list[dict],
        vectors: list[list[float]],
    ) -> bool:
        directory = self._directory(document_id)
        if directory is None:
            return False
        with self._lock:
            if not directory.is_dir():
                return False
            metadata = self._read_metadata(directory)
            if metadata is None or metadata["status"] != "processing":
                return False
            self._write_json(directory / "fragments.json", fragments)
            self._write_json(directory / "vectors.json", vectors)
            metadata["fragment_count"] = len(fragments)
            metadata["status"] = "ready"
            metadata["error"] = None
            self._write_json(self._metadata_path(directory), metadata)
            return True

    def load_index(self, document_id: str) -> tuple[list[dict], list[list[float]]]:
        directory = self._directory(document_id)
        if directory is None or not directory.is_dir():
            raise FileNotFoundError(document_id)
        with self._lock:
            metadata = self._read_metadata(directory)
            if metadata is None or metadata["status"] != "ready":
                raise ValueError("El documento no está listo.")
            with (directory / "fragments.json").open("r", encoding="utf-8") as file:
                fragments = json.load(file)
            with (directory / "vectors.json").open("r", encoding="utf-8") as file:
                vectors = json.load(file)
            return fragments, vectors

    def delete(self, document_id: str) -> bool:
        directory = self._directory(document_id)
        if directory is None:
            return False
        with self._lock:
            if not directory.is_dir():
                return False
            shutil.rmtree(directory)
            return True

    def recover_interrupted(self) -> None:
        for metadata in self.list_documents():
            if metadata["status"] in {"queued", "processing"}:
                self.update_status(
                    metadata["id"],
                    "failed",
                    "El procesamiento se interrumpió al reiniciar el servidor.",
                )
