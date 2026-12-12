from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass

from api.rag_config import get_rag_config


class DocumentExtractionError(Exception):
    pass


@dataclass(frozen=True)
class PageText:
    text: str
    page: int | None


def extract_document(content: bytes, extension: str) -> list[PageText]:
    if extension == ".pdf":
        return _extract_pdf(content)
    if extension == ".txt":
        return _extract_text(content)
    if extension == ".docx":
        return _extract_docx(content)
    raise DocumentExtractionError("Tipo de documento no soportado.")


def _extract_pdf(content: bytes) -> list[PageText]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content), strict=False)
        pages = [
            PageText(text=page.extract_text() or "", page=page_number)
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:
        raise DocumentExtractionError("No se pudo leer el PDF.") from exc
    return _require_text(pages)


def _extract_text(content: bytes) -> list[PageText]:
    try:
        text = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError("No se pudo decodificar el TXT en UTF-8.") from exc
    return _require_text([PageText(text=text, page=None)])


def _extract_docx(content: bytes) -> list[PageText]:
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            xml_content = archive.read("word/document.xml")
        root = ET.fromstring(xml_content)
        paragraphs = []
        for paragraph in root.iter(f"{namespace}p"):
            text = "".join(
                node.text or ""
                for node in paragraph.iter(f"{namespace}t")
            )
            if text.strip():
                paragraphs.append(text)
    except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as exc:
        raise DocumentExtractionError("No se pudo leer el DOCX.") from exc
    return _require_text([PageText(text="\n".join(paragraphs), page=None)])


def _require_text(pages: list[PageText]) -> list[PageText]:
    pages = [page for page in pages if page.text.strip()]
    if not pages:
        raise DocumentExtractionError("El documento no contiene texto extraíble.")
    return pages


def split_pages(pages: list[PageText]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    config = get_rag_config()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
        separators=config["separators"],
    )

    fragments = []
    for page in pages:
        for text in splitter.split_text(page.text):
            if text.strip():
                fragments.append({"text": text, "page": page.page})
    if not fragments:
        raise DocumentExtractionError("El documento no produjo fragmentos de texto.")
    return fragments
