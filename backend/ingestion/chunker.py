"""Section-aware document chunker with rich metadata extraction."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR

FILE_DOC_TYPE_MAP: Dict[str, str] = {
    "about_us.txt": "about",
    "academics.txt": "academics",
    "alumni.txt": "alumni",
    "bus_routes.txt": "transport",
    "contact_and_transport.txt": "contact",
    "departments.txt": "departments",
    "governance_and_leadership.txt": "governance",
    "infrastructure.txt": "infrastructure",
    "news_and_disclosures.txt": "notices",
    "placements.txt": "placements",
    "research.txt": "research",
    "student_life_and_clubs.txt": "student_life",
    "timetable_csd_iv.txt": "timetable",
}

DEPARTMENT_PATTERNS = [
    ("CSE (AI&ML)", re.compile(r"\b(AI\s*&\s*ML|AIML|Artificial Intelligence)\b", re.I)),
    ("CSE (Cyber Security)", re.compile(r"\b(Cyber\s*Security|CSE\s*-?\s*CS)\b", re.I)),
    ("CSE (Data Science)", re.compile(r"\b(Data\s*Science|CSE\s*-?\s*DS)\b", re.I)),
    ("CSBS", re.compile(r"\b(CSBS|Business\s*Systems)\b", re.I)),
    ("CSE", re.compile(r"\b(CSE|Computer Science and Engineering)\b", re.I)),
    ("ECE", re.compile(r"\b(ECE|Electronics and Communication)\b", re.I)),
    ("EEE", re.compile(r"\b(EEE|Electrical and Electronics)\b", re.I)),
    ("EIE", re.compile(r"\b(EIE|Electronics and Instrumentation)\b", re.I)),
    ("VLSI", re.compile(r"\b(VLSI|Electronics Engineering)\b", re.I)),   # BUG-09 fix
    ("IT", re.compile(r"\b(Information Technology|\bIT\b)\b")),
    ("Civil", re.compile(r"\b(Civil Engineering|\bCivil\b)\b", re.I)),
    ("Mechanical", re.compile(r"\b(Mechanical Engineering|\bMech\b)\b", re.I)),
    ("H&S", re.compile(r"\b(Humanities and Sciences|H&S)\b", re.I)),
]

SECTION_HEADER_RE = re.compile(r"^===\s*(.+?)\s*===\s*$", re.MULTILINE)
YEAR_RE = re.compile(r"\b(20\d{2}(?:-\d{2})?)\b")


@dataclass
class DocumentChunk:
    """Represents a single normalized chunk with metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


def _clean_source_name(filename: str) -> str:
    return re.sub(r"\s*\(\d+\)", "", filename).replace(".txt", "").replace("_", " ").title()


def _detect_department(text: str) -> str:
    for dept_name, pattern in DEPARTMENT_PATTERNS:
        if pattern.search(text):
            return dept_name
    return "general"


def _detect_year(section_title: str, text: str) -> str:
    match = YEAR_RE.search(section_title) or YEAR_RE.search(text[:200])
    return match.group(1) if match else "general"


def _split_into_sections(raw_text: str) -> List[tuple[str, str]]:
    """Split a file by === SECTION === headers, preserving header context."""
    matches = list(SECTION_HEADER_RE.finditer(raw_text))
    if not matches:
        return [("General", raw_text.strip())]

    sections: List[tuple[str, str]] = []
    preamble = raw_text[: matches[0].start()].strip()
    if preamble:
        sections.append(("Overview", preamble))

    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        body = raw_text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def load_and_chunk_documents(
    data_dir: Path = DATA_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[DocumentChunk]:
    """Load all .txt files from data_dir, split by section, and return DocumentChunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " | ", ". ", " "],
    )

    chunks: List[DocumentChunk] = []
    txt_files = sorted(data_dir.glob("*.txt"))

    for file_path in txt_files:
        raw_text = file_path.read_text(encoding="utf-8")
        filename = file_path.name
        normalized_filename = re.sub(r"\s*\(\d+\)", "", filename)
        clean_source = _clean_source_name(filename)
        doc_type = FILE_DOC_TYPE_MAP.get(normalized_filename, "general")

        sections = _split_into_sections(raw_text)
        for sec_idx, (section_title, section_body) in enumerate(sections):
            sub_chunks = splitter.split_text(section_body)
            for sub_idx, sub_text in enumerate(sub_chunks):
                enriched_text = f"[Source: {clean_source} | Section: {section_title}]\n{sub_text.strip()}"
                department = _detect_department(f"{section_title}\n{sub_text}")
                year = _detect_year(section_title, sub_text)
                chunk_id = f"{file_path.stem}__s{sec_idx}_c{sub_idx}"

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=enriched_text,
                        metadata={
                            "source_file": filename,
                            "source": clean_source,
                            "section": section_title,
                            "doc_type": doc_type,
                            "department": department,
                            "year": year,
                        },
                    )
                )

    return chunks
