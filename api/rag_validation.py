from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import PurePosixPath

from fastapi import Request

from api.rag_errors import RagAPIError

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_BATCH_BYTES = 50 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 512 * 1024
MAX_MULTIPART_BYTES = MAX_BATCH_BYTES + MAX_MULTIPART_OVERHEAD
MAX_FILES = 10
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


@dataclass(frozen=True)
class ValidatedUpload:
    name: str
    extension: str
    content: bytes


def sanitize_filename(filename: str) -> str:
    filename = filename.replace("\\", "/")
    name = PurePosixPath(filename).name
    name = "".join(
        character
        for character in name
        if ord(character) >= 32 and ord(character) != 127
    )
    name = name.replace(":", "_").strip().rstrip(". ")
    if not name or name in {".", ".."}:
        raise RagAPIError(422, "invalid_filename", "El nombre del archivo no es válido.")

    stem, suffix = PurePosixPath(name).stem, PurePosixPath(name).suffix
    if len(name) > 255:
        name = stem[: 255 - len(suffix)] + suffix
    return name


def _validate_content(extension: str, content: bytes) -> None:
    if extension == ".pdf":
        if not content.startswith(b"%PDF"):
            raise RagAPIError(422, "invalid_content", "El contenido no es un PDF válido.")
        return

    if extension == ".txt":
        try:
            text = content.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RagAPIError(422, "invalid_content", "El TXT debe estar codificado en UTF-8.") from exc
        if "\x00" in text:
            raise RagAPIError(422, "invalid_content", "El TXT contiene bytes no válidos.")
        return

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            document_info = archive.getinfo("word/document.xml")
            if document_info.file_size > MAX_BATCH_BYTES:
                raise RagAPIError(422, "invalid_content", "El DOCX supera el tamaño descomprimido permitido.")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise RagAPIError(
            422,
            "invalid_content",
            "El contenido DOCX debe ser un ZIP que incluya word/document.xml.",
        ) from exc


def validate_uploads(files: list[tuple[str, bytes]]) -> list[ValidatedUpload]:
    if not 1 <= len(files) <= MAX_FILES:
        raise RagAPIError(422, "invalid_file_count", "Debe enviar entre 1 y 10 archivos.")

    validated = []
    total_bytes = 0
    for raw_name, content in files:
        name = sanitize_filename(raw_name)
        extension = PurePosixPath(name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise RagAPIError(415, "unsupported_file_type", "Solo se aceptan archivos PDF, TXT o DOCX.")
        if len(content) > MAX_FILE_BYTES:
            raise RagAPIError(413, "file_too_large", "Cada archivo debe pesar como máximo 25 MiB.")

        total_bytes += len(content)
        if total_bytes > MAX_BATCH_BYTES:
            raise RagAPIError(413, "batch_too_large", "El lote debe pesar como máximo 50 MiB.")

        _validate_content(extension, content)
        validated.append(ValidatedUpload(name=name, extension=extension, content=content))
    return validated


async def parse_multipart_files(request: Request) -> list[ValidatedUpload]:
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise RagAPIError(422, "invalid_multipart", "La carga debe usar multipart/form-data.")

    declared_length = request.headers.get("content-length")
    if declared_length is not None:
        try:
            if int(declared_length) > MAX_MULTIPART_BYTES:
                raise RagAPIError(413, "batch_too_large", "El lote supera el tamaño máximo permitido.")
        except ValueError as exc:
            raise RagAPIError(422, "invalid_multipart", "Content-Length no es válido.") from exc

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_MULTIPART_BYTES:
            raise RagAPIError(413, "batch_too_large", "El lote supera el tamaño máximo permitido.")
        body.extend(chunk)

    headers = (
        f"Content-Type: {content_type}\r\n"
        "MIME-Version: 1.0\r\n\r\n"
    ).encode("latin-1")
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    if not message.is_multipart():
        raise RagAPIError(422, "invalid_multipart", "El cuerpo multipart no es válido.")

    files = []
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            raise RagAPIError(422, "invalid_multipart", "La parte multipart no es válida.")
        field_name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if field_name != "files" or filename is None:
            raise RagAPIError(422, "invalid_multipart", "Cada archivo debe enviarse en el campo files.")
        files.append((filename, part.get_payload(decode=True) or b""))

    return validate_uploads(files)
