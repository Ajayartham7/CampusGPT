"""
Build the ChromaDB vector store from the CampusGPT knowledge-base files.

Improvements over naive character splitting:
  1. Section-aware chunking for curated .txt files (keeps FAQ pairs and
     `--- SECTION ---` blocks intact instead of shredding them at 200 chars).
  2. Contextual header injection ([College | Source | Section]) on every chunk
     so no chunk loses its institutional or temporal identity.
  3. Page-aware PDF loading with page numbers preserved in metadata.
  4. Explicit, env-configurable embedding model shared with chatbot.py.

Run once after cloning, or whenever source files change:
    cd backend
    python vectorize_documents.py
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── configuration ────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")
load_dotenv(BASE_DIR / ".env")

RAG_DATA_DIR = BASE_DIR / "rag_data"
PDF_DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db_dir"

COLLEGE_NAME = os.getenv("COLLEGE_NAME", "CVR College of Engineering")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-mpnet-base-v2",
)

# Chunk limits for long sections and PDF pages (characters)
MAX_SECTION_CHARS = 1200
SUBCHUNK_SIZE = 900
SUBCHUNK_OVERLAP = 150

SECTION_DIVIDER_RE = re.compile(r"(?m)^---\s*(.+?)\s*---\s*$")
FAQ_SPLIT_RE = re.compile(r"(?m)^(?=Q:\s*)")
HEADER_KV_RE = re.compile(r"^(COLLEGE|SECTION|DEPARTMENT)\s*:\s*(.+)$", re.IGNORECASE)


# ── helpers ──────────────────────────────────────────────────────────────────

def _build_sub_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=SUBCHUNK_SIZE,
        chunk_overlap=SUBCHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _extract_file_headers(text: str) -> tuple[dict[str, str], str]:
    """Extract leading COLLEGE / SECTION / DEPARTMENT metadata lines."""
    headers: dict[str, str] = {}
    lines = text.splitlines()
    body_start = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            body_start = idx + 1
            continue
        match = HEADER_KV_RE.match(stripped)
        if match:
            headers[match.group(1).lower()] = match.group(2).strip()
            body_start = idx + 1
        else:
            break

    body = "\n".join(lines[body_start:]).strip()
    return headers, body


def _make_contextual_doc(
    body: str,
    *,
    college: str,
    source: str,
    section: str,
    doc_type: str,
    chunk_index: int,
    extra_metadata: dict | None = None,
) -> Document:
    """Attach structured metadata and prepend a context header to page_content."""
    header = f"[College: {college} | Source: {source} | Section: {section}]"
    content = f"{header}\n{body.strip()}"
    metadata = {
        "college": college,
        "source": source,
        "section": section,
        "doc_type": doc_type,
        "chunk_index": chunk_index,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return Document(page_content=content, metadata=metadata)


def _split_if_oversized(
    body: str,
    *,
    college: str,
    source: str,
    section: str,
    doc_type: str,
    start_index: int,
    extra_metadata: dict | None = None,
) -> list[Document]:
    """Keep a logical section intact unless it exceeds MAX_SECTION_CHARS."""
    cleaned = body.strip()
    if not cleaned:
        return []

    if len(cleaned) <= MAX_SECTION_CHARS:
        return [
            _make_contextual_doc(
                cleaned,
                college=college,
                source=source,
                section=section,
                doc_type=doc_type,
                chunk_index=start_index,
                extra_metadata=extra_metadata,
            )
        ]

    splitter = _build_sub_splitter()
    parts = splitter.split_text(cleaned)
    docs: list[Document] = []
    for offset, part in enumerate(parts):
        docs.append(
            _make_contextual_doc(
                part,
                college=college,
                source=source,
                section=f"{section} (Part {offset + 1}/{len(parts)})",
                doc_type=doc_type,
                chunk_index=start_index + offset,
                extra_metadata=extra_metadata,
            )
        )
    return docs


# ── section-aware loaders ────────────────────────────────────────────────────

def chunk_txt_file(path: Path) -> list[Document]:
    """Load a curated .txt file and split it along its natural structure."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    headers, body = _extract_file_headers(raw_text)
    college = headers.get("college", COLLEGE_NAME)
    default_section = (
        headers.get("section")
        or headers.get("department")
        or path.stem.replace("_", " ").title()
    )
    extra_meta = {}
    if "department" in headers:
        extra_meta["department"] = headers["department"]

    chunks: list[Document] = []

    # Case 1: FAQ file (Q: ... A: ... blocks)
    if re.search(r"(?m)^Q:\s*", body):
        qa_blocks = [b.strip() for b in FAQ_SPLIT_RE.split(body) if b.strip()]
        for block in qa_blocks:
            first_line = block.splitlines()[0]
            q_label = first_line[2:].strip()[:80] if first_line.startswith("Q:") else "FAQ"
            chunks.extend(
                _split_if_oversized(
                    block,
                    college=college,
                    source=path.name,
                    section=f"FAQ - {q_label}",
                    doc_type="faq",
                    start_index=len(chunks),
                    extra_metadata=extra_meta,
                )
            )
        return chunks

    # Case 2: Section-delimited file (`--- SECTION NAME ---`)
    matches = list(SECTION_DIVIDER_RE.finditer(body))
    if matches:
        # Optional preamble before the first `--- ... ---` divider
        preamble = body[: matches[0].start()].strip()
        if preamble:
            chunks.extend(
                _split_if_oversized(
                    preamble,
                    college=college,
                    source=path.name,
                    section=f"{default_section} - Overview",
                    doc_type="txt",
                    start_index=len(chunks),
                    extra_metadata=extra_meta,
                )
            )

        for i, match in enumerate(matches):
            section_title = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            section_body = body[start:end].strip()
            if not section_body:
                continue

            chunks.extend(
                _split_if_oversized(
                    f"--- {section_title} ---\n{section_body}",
                    college=college,
                    source=path.name,
                    section=section_title,
                    doc_type="txt",
                    start_index=len(chunks),
                    extra_metadata=extra_meta,
                )
            )
        return chunks

    # Case 3: Paragraph/heading-block file (e.g., 01_college_overview.txt)
    # Re-include leading key-value lines like LOCATION / EAMCET CODE if present
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    for para in paragraphs:
        first_line = para.splitlines()[0].rstrip(":").strip()
        section_name = first_line[:60] if first_line else default_section
        chunks.extend(
            _split_if_oversized(
                para,
                college=college,
                source=path.name,
                section=section_name,
                doc_type="txt",
                start_index=len(chunks),
                extra_metadata=extra_meta,
            )
        )
    return chunks


def load_txt_chunks(directory: Path) -> list[Document]:
    all_chunks: list[Document] = []
    for path in sorted(directory.glob("*.txt")):
        try:
            file_chunks = chunk_txt_file(path)
            all_chunks.extend(file_chunks)
            print(f"  ✓ {path.name} → {len(file_chunks)} chunk(s)")
        except Exception as exc:
            print(f"  ✗ {path.name}: {exc}")
    return all_chunks


def load_pdf_chunks(directory: Path) -> list[Document]:
    """Load PDFs page-by-page so page numbers are preserved in metadata."""
    all_chunks: list[Document] = []
    for path in sorted(directory.glob("*.pdf")):
        try:
            reader = PdfReader(str(path))
            file_chunks: list[Document] = []
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if not page_text:
                    continue
                file_chunks.extend(
                    _split_if_oversized(
                        page_text,
                        college=COLLEGE_NAME,
                        source=path.name,
                        section=f"Page {page_num}",
                        doc_type="pdf",
                        start_index=len(file_chunks),
                        extra_metadata={"page": page_num},
                    )
                )
            all_chunks.extend(file_chunks)
            print(f"  ✓ {path.name} ({len(reader.pages)} pages) → {len(file_chunks)} chunk(s)")
        except Exception as exc:
            print(f"  ✗ {path.name}: {exc}")
    return all_chunks


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    chunks: list[Document] = []

    if RAG_DATA_DIR.exists():
        print(f"\nLoading & chunking text files from {RAG_DATA_DIR.name}/...")
        txt_chunks = load_txt_chunks(RAG_DATA_DIR)
        print(f"  → {len(txt_chunks)} text chunk(s) created.")
        chunks.extend(txt_chunks)
    else:
        print(f"⚠  {RAG_DATA_DIR} not found, skipping.")

    if PDF_DATA_DIR.exists():
        print(f"\nLoading & chunking PDFs from {PDF_DATA_DIR.name}/...")
        pdf_chunks = load_pdf_chunks(PDF_DATA_DIR)
        print(f"  → {len(pdf_chunks)} PDF chunk(s) created.")
        chunks.extend(pdf_chunks)
    else:
        print(f"⚠  {PDF_DATA_DIR} not found, skipping.")

    if not chunks:
        print("\n✗ No chunks created. Add files to rag_data/ or data/ and re-run.")
        return

    avg_len = sum(len(c.page_content) for c in chunks) / len(chunks)
    print(f"\nTotal chunks ready: {len(chunks)} (avg {avg_len:.0f} chars/chunk)")

    # Wipe existing vector DB and rebuild cleanly
    if VECTOR_DB_DIR.exists():
        print(f"\nClearing existing vector store at {VECTOR_DB_DIR.name}/...")
        shutil.rmtree(VECTOR_DB_DIR)
    VECTOR_DB_DIR.mkdir(parents=True)

    print(f"\nLoading embedding model: {EMBEDDING_MODEL} ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Building ChromaDB vector store...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
    )

    print(
        f"\n✓ Vector store ready — {len(chunks)} section-aware chunks stored in "
        f"{VECTOR_DB_DIR.name}/"
    )


if __name__ == "__main__":
    main()