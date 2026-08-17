"""Document Packet Intelligence & Evidence Retrieval.

A three-stage pipeline over a PDF containing several independent documents:

  stage 0  ingest  : PDF -> Packet (text via native layer + OCR, layout from pixels)
  stage 1  split   : Packet -> DocumentSpan[] (boundaries, page groups, type, confidence)
  stage 2  structure: DocumentSpan -> StructuredDocument (hierarchy, metadata, chunks)
  stage 3  retrieve: query -> Evidence[] (text, doc id, page ref, score)
"""

__version__ = "1.0.0"
