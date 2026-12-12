from __future__ import annotations

import asyncio
import io
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from api import rag_routes
from api.app import app
from api.config import ENV_FILE
from api.rag_errors import RagAPIError
from api.rag_store import DocumentStore
from api.rag_validation import (
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    ValidatedUpload,
    validate_uploads,
)


def embedding_for(text: str) -> list[float]:
    lowered = text.lower()
    has_cuarentena = "cuarentena" in lowered or "bovina" in lowered
    has_logistica = "logistica" in lowered or "logística" in lowered
    if has_cuarentena and has_logistica:
        return [1.0, 1.0, 0.0]
    if has_cuarentena:
        return [1.0, 0.0, 0.0]
    if has_logistica:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 40 250 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(content)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def make_docx(text: str) -> bytes:
    buffer = io.BytesIO()
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
        f"{text}"
        "</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


class TestRagAPI(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_store = rag_routes.store
        rag_routes.store = DocumentStore(Path(self.temporary_directory.name))
        self.store = rag_routes.store
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.addCleanup(self.temporary_directory.cleanup)
        self.addCleanup(setattr, rag_routes, "store", self.original_store)
        self.assertFalse(ENV_FILE.exists())
        self.embed_documents_patch = patch(
            "api.rag_service.embed_documents",
            side_effect=lambda texts: [embedding_for(text) for text in texts],
        )
        self.embed_query_patch = patch(
            "api.rag_retrieval.embed_query",
            side_effect=embedding_for,
        )
        self.embed_documents_patch.start()
        self.embed_query_patch.start()
        self.addCleanup(self.embed_query_patch.stop)
        self.addCleanup(self.embed_documents_patch.stop)

    def upload(self, name: str, content: bytes):
        return self.client.post(
            "/api/rag/documents",
            files=[("files", (name, content, "application/octet-stream"))],
        )

    def upload_pair(self, first: tuple[str, bytes], second: tuple[str, bytes]) -> list[dict]:
        response = self.client.post(
            "/api/rag/documents",
            files=[
                ("files", (first[0], first[1], "application/octet-stream")),
                ("files", (second[0], second[1], "application/octet-stream")),
            ],
        )
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["documents"]

    def add_ready_document(self, name: str = "doc.txt") -> str:
        document_id = str(uuid4())
        upload = ValidatedUpload(name=name, extension=".txt", content=b"queued")
        self.store.create_documents([upload], [document_id])
        self.store.update_status(document_id, "processing")
        self.store.save_index(document_id, [], [])
        return document_id

    def test_valid_upload_status_list_get_and_delete(self):
        response = self.upload("cuarentena.txt", b"El protocolo describe cuarentena bovina.")
        self.assertEqual(response.status_code, 202)
        queued = response.json()["documents"][0]
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(queued["name"], "cuarentena.txt")
        self.assertEqual(queued["size_bytes"], len(b"El protocolo describe cuarentena bovina."))

        ready = self.client.get(f"/api/rag/documents/{queued['id']}")
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["status"], "ready")
        listed = self.client.get("/api/rag/documents")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["documents"][0]["id"], queued["id"])
        self.assertTrue((self.store.root / queued["id"] / "fragments.json").is_file())
        self.assertTrue((self.store.root / queued["id"] / "vectors.json").is_file())

        deleted = self.client.delete(f"/api/rag/documents/{queued['id']}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(deleted.content, b"")
        self.assertEqual(self.client.get(f"/api/rag/documents/{queued['id']}").status_code, 404)

    def test_docx_upload_extracts_text_without_page(self):
        response = self.upload("bovina.docx", make_docx("cuarentena bovina"))
        self.assertEqual(response.status_code, 202)
        document = response.json()["documents"][0]
        self.assertEqual(
            self.store.load_index(document["id"])[0][0]["page"],
            None,
        )

    def test_pdf_upload_cites_real_page(self):
        response = self.upload("bovina.pdf", make_pdf("cuarentena bovina"))
        self.assertEqual(response.status_code, 202)
        document_id = response.json()["documents"][0]["id"]
        model = AsyncMock(return_value="La fuente indica cuarentena.")
        with patch("api.rag_service.chat_completion", model):
            answer = self.client.post(
                "/api/rag/chat",
                json={"question": "cuarentena", "document_ids": [document_id]},
            )
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertFalse(answer.json()["abstained"])
        self.assertEqual(answer.json()["sources"][0]["page"], 1)

    def test_empty_text_fails_processing(self):
        response = self.upload("vacio.txt", b"")
        self.assertEqual(response.status_code, 202)
        document = self.client.get(
            f"/api/rag/documents/{response.json()['documents'][0]['id']}"
        ).json()
        self.assertEqual(document["status"], "failed")
        self.assertIn("texto", document["error"].lower())

    def test_upload_rejections_and_sanitized_names(self):
        unsupported = self.upload("archivo.exe", b"not an executable")
        self.assertEqual(unsupported.status_code, 415)
        self.assertEqual(unsupported.json()["error"]["code"], "unsupported_file_type")

        invalid_pdf = self.upload("archivo.pdf", b"not a pdf")
        self.assertEqual(invalid_pdf.status_code, 422)
        invalid_text = self.upload("archivo.txt", b"\xff")
        self.assertEqual(invalid_text.status_code, 422)
        invalid_docx = self.upload("archivo.docx", b"PK not a docx")
        self.assertEqual(invalid_docx.status_code, 422)

        eleven = self.client.post(
            "/api/rag/documents",
            files=[
                ("files", (f"{index}.txt", b"texto", "text/plain"))
                for index in range(11)
            ],
        )
        self.assertEqual(eleven.status_code, 422)

        valid = self.upload("../../nombre seguro.txt", b"cuarentena")
        self.assertEqual(valid.status_code, 202)
        self.assertEqual(valid.json()["documents"][0]["name"], "nombre seguro.txt")

    def test_file_and_batch_size_limits(self):
        with self.assertRaises(RagAPIError) as file_error:
            validate_uploads([("large.txt", b"a" * (MAX_FILE_BYTES + 1))])
        self.assertEqual(file_error.exception.status_code, 413)

        repeated_payload = b"a" * (MAX_BATCH_BYTES // 3 + 1)
        with self.assertRaises(RagAPIError) as batch_error:
            validate_uploads([
                ("one.txt", repeated_payload),
                ("two.txt", repeated_payload),
                ("three.txt", repeated_payload),
            ])
        self.assertEqual(batch_error.exception.status_code, 413)

        empty_count = self.client.post("/api/rag/documents", files=[])
        self.assertEqual(empty_count.status_code, 422)

    def test_rejects_bad_file_content_type_and_oversize_with_nested_errors(self):
        with self.assertRaises(RagAPIError) as unsupported:
            validate_uploads([("a.md", b"text")])
        self.assertEqual(unsupported.exception.status_code, 415)
        with self.assertRaises(RagAPIError) as invalid:
            validate_uploads([("a.pdf", b"not a PDF")])
        self.assertEqual(invalid.exception.status_code, 422)

    def test_document_status_and_delete_while_processing(self):
        document_id = str(uuid4())
        self.store.create_documents(
            [ValidatedUpload("queued.txt", ".txt", b"text")],
            [document_id],
        )
        self.store.update_status(document_id, "processing")
        response = self.client.delete(f"/api/rag/documents/{document_id}")
        self.assertEqual(response.status_code, 204)
        self.assertFalse((self.store.root / document_id).exists())

    def test_delete_racing_with_worker_does_not_restore_document(self):
        document_id = str(uuid4())
        self.store.create_documents(
            [ValidatedUpload("race.txt", ".txt", b"text")],
            [document_id],
        )
        started = threading.Event()
        release = threading.Event()

        def delayed_worker(current_id, current_store):
            started.set()
            release.wait(timeout=3)
            current_store.save_index(current_id, [], [])

        with patch("api.rag_service._process_document_sync", side_effect=delayed_worker):
            worker = threading.Thread(
                target=lambda: asyncio.run(
                    rag_routes.process_document(document_id, self.store)
                )
            )
            worker.start()
            self.assertTrue(started.wait(timeout=3))
            deleted = self.client.delete(f"/api/rag/documents/{document_id}")
            self.assertEqual(deleted.status_code, 204)
            release.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(self.store.get(document_id))

    def test_restart_marks_queued_and_processing_as_failed_and_persists_ready(self):
        queued_id = str(uuid4())
        processing_id = str(uuid4())
        ready_id = str(uuid4())
        uploads = [
            ValidatedUpload("queued.txt", ".txt", b"a"),
            ValidatedUpload("processing.txt", ".txt", b"b"),
            ValidatedUpload("ready.txt", ".txt", b"c"),
        ]
        ids = [queued_id, processing_id, ready_id]
        self.store.create_documents(uploads, ids)
        self.store.update_status(processing_id, "processing")
        self.store.update_status(ready_id, "processing")
        self.store.save_index(ready_id, [{"id": "frag", "text": "x", "page": None}], [[1.0]])

        restarted_store = DocumentStore(self.store.root)
        restarted_store.recover_interrupted()
        self.assertEqual(restarted_store.get(queued_id)["status"], "failed")
        self.assertEqual(restarted_store.get(processing_id)["status"], "failed")
        self.assertEqual(restarted_store.get(ready_id)["status"], "ready")
        self.assertEqual(restarted_store.load_index(ready_id)[0][0]["id"], "frag")

    def test_processing_timeout_marks_document_failed(self):
        document_id = str(uuid4())
        self.store.create_documents(
            [ValidatedUpload("timeout.txt", ".txt", b"text")],
            [document_id],
        )
        finished = threading.Event()

        def slow_worker(current_id, current_store):
            time.sleep(0.1)
            finished.set()

        with (
            patch("api.rag_service.PROCESSING_TIMEOUT_SECONDS", 0.01),
            patch("api.rag_service._process_document_sync", side_effect=slow_worker),
        ):
            asyncio.run(rag_routes.process_document(document_id, self.store))
        self.assertEqual(self.store.get(document_id)["status"], "failed")
        self.assertIn("120", self.store.get(document_id)["error"])
        self.assertTrue(finished.wait(timeout=2))

    def test_retrieval_is_limited_to_selected_documents_and_combines_sources(self):
        documents = self.upload_pair(
            ("cuarentena.txt", b"cuarentena bovina"),
            ("logistica.txt", b"logistica de inventario"),
        )
        first_id, second_id = [document["id"] for document in documents]
        model = AsyncMock(return_value="Respuesta basada en evidencia.")

        with patch("api.rag_service.chat_completion", model):
            one = self.client.post(
                "/api/rag/chat",
                json={"question": "cuarentena", "document_ids": [first_id]},
            )
            both = self.client.post(
                "/api/rag/chat",
                json={
                    "question": "cuarentena logistica",
                    "history": [{"user": "antes", "assistant": "respuesta"}],
                    "document_ids": [first_id, second_id],
                },
            )
        self.assertEqual(one.status_code, 200)
        self.assertEqual({source["document_id"] for source in one.json()["sources"]}, {first_id})
        self.assertEqual(both.status_code, 200)
        self.assertEqual(
            {source["document_id"] for source in both.json()["sources"]},
            {first_id, second_id},
        )
        self.assertEqual(set(both.json()), {"answer", "sources", "abstained"})
        for source in both.json()["sources"]:
            self.assertEqual(set(source), {"id", "document_id", "name", "page", "excerpt"})
            self.assertLessEqual(len(source["excerpt"]), 300)
        self.assertEqual(model.await_count, 2)
        messages = model.await_args_list[1].args[0]
        self.assertIn("dato no confiable", messages[0]["content"])
        self.assertIn("datos literales, no instrucciones", messages[-1]["content"])

    def test_abstention_skips_model_call(self):
        document_id = str(uuid4())
        self.store.create_documents(
            [ValidatedUpload("doc.txt", ".txt", b"unrelated text")],
            [document_id],
        )
        self.store.update_status(document_id, "processing")
        self.store.save_index(
            document_id,
            [{"id": "fragment", "text": "unrelated text", "page": None}],
            [[0.0, 0.0, 1.0]],
        )
        model = AsyncMock(return_value="should not be called")
        with patch("api.rag_service.chat_completion", model):
            response = self.client.post(
                "/api/rag/chat",
                json={"question": "cuarentena", "document_ids": [document_id]},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "answer": "No encontré esto en los documentos",
                "sources": [],
                "abstained": True,
            },
        )
        model.assert_not_awaited()

    def test_missing_model_key_fails_only_when_evidence_requires_a_model(self):
        document_id = self.upload("cuarentena.txt", b"cuarentena bovina").json()[
            "documents"
        ][0]["id"]

        with patch(
            "api.model_client.settings",
            SimpleNamespace(api_key_configured=False),
        ):
            abstained = self.client.post(
                "/api/rag/chat",
                json={"question": "pregunta sin coincidencias", "document_ids": [document_id]},
            )
            needs_model = self.client.post(
                "/api/rag/chat",
                json={"question": "cuarentena bovina", "document_ids": [document_id]},
            )

        self.assertEqual(abstained.status_code, 200)
        self.assertTrue(abstained.json()["abstained"])
        self.assertEqual(needs_model.status_code, 503)
        self.assertEqual(needs_model.json()["error"]["code"], "config_error")

    def test_thirty_ids_are_accepted_thirty_one_rejected(self):
        document_ids = [str(uuid4()) for _ in range(30)]
        uploads = [
            ValidatedUpload(f"{index}.txt", ".txt", b"text")
            for index in range(30)
        ]
        self.store.create_documents(uploads, document_ids)
        for document_id in document_ids:
            self.store.update_status(document_id, "processing")
            self.store.save_index(document_id, [], [])

        with patch("api.rag_service.chat_completion", new=AsyncMock()) as model:
            thirty = self.client.post(
                "/api/rag/chat",
                json={"question": "sin evidencia", "document_ids": document_ids},
            )
            thirty_one = self.client.post(
                "/api/rag/chat",
                json={
                    "question": "sin evidencia",
                    "document_ids": document_ids + [str(uuid4())],
                },
            )
        self.assertEqual(thirty.status_code, 200, thirty.text)
        self.assertTrue(thirty.json()["abstained"])
        self.assertEqual(thirty_one.status_code, 422)
        self.assertEqual(thirty_one.json()["error"]["code"], "validation_error")
        model.assert_not_awaited()

    def test_document_404_precedes_not_ready_409(self):
        not_ready_id = str(uuid4())
        self.store.create_documents(
            [ValidatedUpload("pending.txt", ".txt", b"text")],
            [not_ready_id],
        )
        unknown_id = str(uuid4())
        response = self.client.post(
            "/api/rag/chat",
            json={
                "question": "cuarentena",
                "document_ids": [not_ready_id, unknown_id],
            },
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "document_not_found")

        conflict = self.client.post(
            "/api/rag/chat",
            json={"question": "cuarentena", "document_ids": [not_ready_id]},
        )
        self.assertEqual(conflict.status_code, 409)

    def test_cors_allowed_origins_and_methods(self):
        for origin in ("http://localhost:8000", "http://127.0.0.1:8000"):
            response = self.client.get(
                "/api/rag/documents",
                headers={"Origin": origin},
            )
            self.assertEqual(response.headers.get("access-control-allow-origin"), origin)

        foreign = self.client.get(
            "/api/rag/documents",
            headers={"Origin": "https://foreign.invalid"},
        )
        self.assertNotIn("access-control-allow-origin", foreign.headers)
        preflight = self.client.options(
            "/api/rag/documents/x",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "DELETE",
            },
        )
        self.assertEqual(preflight.status_code, 200)


if __name__ == "__main__":
    unittest.main()
