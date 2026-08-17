"""HTTP API. Optional -- the CLI is the primary interface.

    POST /inject      multipart PDF  -> stage 1 result + document list
    POST /query       {"query": "...", "top_k": 5} -> evidence
    GET  /documents   what is in the workspace
    GET  /documents/{doc_id}   the full structured document
    GET  /health

The models are loaded once at startup, not per request: the encoder alone takes ~20 s to load
and ~450 MB resident, so a per-request load would dominate every response.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from contextlib import asynccontextmanager

try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from pydantic import BaseModel
except ImportError as exc:                                    # pragma: no cover
    raise SystemExit("the API needs fastapi and uvicorn: pip install 'dpi[api]'") from exc

from .pipeline import DocumentIntelligence

WORKSPACE = os.environ.get("DPI_WORKSPACE", "artifacts/workspace")
MODEL_DIR = os.environ.get("DPI_MODEL_DIR", "artifacts/stage1")

_di: DocumentIntelligence | None = None


@asynccontextmanager
async def lifespan(app):
    """Load the models before the first request, not during it.

    The encoder takes ~20 s to load and ~450 MB resident. Loading it lazily would make the first
    request after every restart time out, and loading it per request would make every request do
    so. `on_event("startup")` does the same job and is deprecated.
    """
    engine()
    yield


app = FastAPI(title="Document Packet Intelligence",
              description="Document boundary detection, structuring and evidence retrieval.",
              version="1.0.0", lifespan=lifespan)


def engine() -> DocumentIntelligence:
    global _di
    if _di is None:
        _di = DocumentIntelligence(workspace=WORKSPACE, model_dir=MODEL_DIR)
        _di.load_workspace()
    return _di


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    doc_type: str | None = None
    packet_id: str | None = None


@app.get("/health")
def health():
    di = engine()
    return {"status": "ok", **di.summary()}


@app.post("/inject")
async def inject(file: UploadFile = File(...), mode: str = "auto", dpi: int = 150,
                 lang: str = "eng"):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="only PDF uploads are accepted")
    di = engine()

    # Written to a temp file rather than held in memory: pdfium wants a path, and a 5,000-page
    # packet has no business sitting in the request handler's heap.
    suffix = Path(file.filename).name
    tmp_dir = Path(tempfile.mkdtemp(prefix="dpi_upload_"))
    tmp = tmp_dir / suffix
    try:
        tmp.write_bytes(await file.read())
        info = di.inject(tmp, mode=mode, dpi=dpi, lang=lang, reuse_cached=False)
    finally:
        tmp.unlink(missing_ok=True)
        tmp_dir.rmdir()
    return info


@app.post("/query")
def query(req: QueryRequest):
    di = engine()
    if not di.documents:
        raise HTTPException(status_code=409,
                            detail="no documents indexed; POST a PDF to /inject first")
    return di.query(req.query, top_k=req.top_k, doc_type=req.doc_type,
                    packet_id=req.packet_id).to_dict()


@app.get("/documents")
def documents():
    di = engine()
    return {"n_documents": len(di.documents), "documents": [
        {"doc_id": d.doc_id, "packet_id": d.packet_id, "type": d.doc_type,
         "topic": d.topic, "title": d.title, "pages": [d.start_page, d.end_page],
         "n_chunks": len(d.chunks), "metadata": d.metadata}
        for d in di.documents]}


@app.get("/documents/{doc_id:path}")
def document(doc_id: str):
    di = engine()
    for d in di.documents:
        if d.doc_id == doc_id:
            return d.to_dict()
    raise HTTPException(status_code=404, detail=f"no document {doc_id!r}")


def main():
    import uvicorn
    uvicorn.run(app, host=os.environ.get("DPI_HOST", "0.0.0.0"),
                port=int(os.environ.get("DPI_PORT", "8000")))


if __name__ == "__main__":
    main()
