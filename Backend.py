"""Build the resume chatbot's FAISS index from the current Bhavna.pdf.

Run ``python Backend.py`` after replacing the PDF. The output metadata format is
compatible with app.py and app_local.py (a list of dictionaries with a ``text``
field).
"""

from __future__ import annotations

import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_community.document_loaders import PDFPlumberLoader
from sentence_transformers import SentenceTransformer

# Resolve data paths relative to this file so the script also works when called
# from another working directory.
ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "Bhavna.pdf"
INDEX_PATH = ROOT / "faiss.index"
METADATA_PATH = ROOT / "metadata.pkl"
EMBEDDING_MODEL = "paraphrase-MiniLM-L6-v2"  # Must match the model in app.py.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def load_pdf(pdf_path: str | Path = PDF_PATH) -> list[tuple[int, str]]:
    """Return non-empty (page number, text) pairs from the current resume."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume PDF not found: {path}")

    pages = PDFPlumberLoader(str(path)).load()
    extracted = []
    for page_number, page in enumerate(pages, start=1):
        text = re.sub(r"[ \t]+", " ", page.page_content or "").strip()
        if text:
            extracted.append((page_number, text))
    if not extracted:
        raise ValueError(f"No selectable text was extracted from {path}")
    return extracted


def _section_for(text: str, current_section: str) -> str:
    """Recognize common visual headings without assuming particular resume items."""
    candidate = re.sub(r"\s+", " ", text.strip(" •●-\t"))
    if (
        candidate
        and len(candidate) <= 70
        and not candidate.endswith((".", ",", ";"))
        and (candidate.isupper() or re.fullmatch(r"[A-Z][A-Za-z &/]+", candidate))
    ):
        return candidate.title()
    return current_section


def create_chunks_from_pages(pages: list[tuple[int, str]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Chunk all extracted resume text, preserving page and section context."""
    chunks: list[str] = []
    metadata: list[dict[str, Any]] = []
    section = "Resume"

    for page_number, page_text in pages:
        page_chunks: list[str] = []
        for paragraph in re.split(r"\n\s*\n|(?<=\.)\s{2,}", page_text):
            paragraph = re.sub(r"\s+", " ", paragraph).strip()
            if not paragraph:
                continue
            previous_section = section
            section = _section_for(paragraph, section)
            # Keep headings with the content that follows, rather than indexing
            # a heading as an answer on its own.
            if section != previous_section or paragraph.istitle() and len(paragraph) < 70:
                continue
            page_chunks.extend(_split_text(paragraph, CHUNK_SIZE, CHUNK_OVERLAP))

        for number, content in enumerate(page_chunks, start=1):
            text = f"Section: {section}\nPage: {page_number}\n{content}"
            chunks.append(text)
            metadata.append({
                "section": section,
                "title": f"{section} (page {page_number})",
                "type": "resume_chunk",
                "page": page_number,
                "text": text,
            })

    if not chunks:
        raise ValueError("The resume did not contain any indexable text")
    return chunks, metadata


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split long paragraphs on word boundaries with a small retrieval overlap."""
    words = text.split()
    result: list[str] = []
    current: list[str] = []
    current_length = 0

    for word in words:
        if current and current_length + len(word) + 1 > size:
            result.append(" ".join(current))
            overlap_words: list[str] = []
            overlap_length = 0
            for prior_word in reversed(current):
                if overlap_length + len(prior_word) + 1 > overlap:
                    break
                overlap_words.insert(0, prior_word)
                overlap_length += len(prior_word) + 1
            current = overlap_words
            current_length = sum(len(item) + 1 for item in current)
        current.append(word)
        current_length += len(word) + 1

    if current:
        result.append(" ".join(current))
    return result


def create_chunks_from_text(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Compatibility helper for callers that already have extracted text."""
    return create_chunks_from_pages([(1, text)])


def build_and_save_index(chunks: list[str], metadata: list[dict[str, Any]]) -> None:
    """Create normalized cosine-similarity vectors and atomically replace artifacts."""
    if not chunks or len(chunks) != len(metadata):
        raise ValueError("Chunks and metadata must be non-empty and have equal lengths")

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype="float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= np.maximum(norms, 1e-12)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Write temporary files next to their destinations, then replace them, so an
    # interrupted build does not leave a partially-written artifact.
    index_tmp = _temporary_path(INDEX_PATH)
    metadata_tmp = _temporary_path(METADATA_PATH)
    try:
        faiss.write_index(index, str(index_tmp))
        with metadata_tmp.open("wb") as handle:
            pickle.dump(metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(index_tmp, INDEX_PATH)
        os.replace(metadata_tmp, METADATA_PATH)
    finally:
        index_tmp.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)


def _temporary_path(destination: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(fd)
    return Path(name)


if __name__ == "__main__":
    print(f"Processing resume: {PDF_PATH}")
    resume_pages = load_pdf(PDF_PATH)
    chunks, metadata = create_chunks_from_pages(resume_pages)
    build_and_save_index(chunks, metadata)
    print(f"Done. Indexed {len(chunks)} chunks from {len(resume_pages)} page(s).")
