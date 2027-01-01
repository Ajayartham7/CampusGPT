"""Parser for timetable_*.txt files in rag_data_clean/.

Reads every file matching timetable_*.txt and produces five lists
of dicts ready to be inserted into SQLite:
  sections, slots, subjects, entries, open_electives
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from backend.config import DATA_DIR

# ---------------------------------------------------------------------------
# Static slot definitions — same for every timetable
# ---------------------------------------------------------------------------
SLOT_DEFINITIONS: List[Dict[str, str]] = [
    {"slot_label": "I",     "start_time": "09:00 AM", "end_time": "10:00 AM"},
    {"slot_label": "II",    "start_time": "10:00 AM", "end_time": "11:00 AM"},
    {"slot_label": "BREAK", "start_time": "11:00 AM", "end_time": "11:10 AM"},
    {"slot_label": "III",   "start_time": "11:10 AM", "end_time": "12:10 PM"},
    {"slot_label": "LUNCH", "start_time": "12:10 PM", "end_time": "12:55 PM"},
    {"slot_label": "IV",    "start_time": "12:55 PM", "end_time": "01:55 PM"},
    {"slot_label": "V",     "start_time": "01:55 PM", "end_time": "02:55 PM"},
    {"slot_label": "VI",    "start_time": "02:55 PM", "end_time": "03:55 PM"},
]

# Maps slot roman numeral label → 0-based position for ordering
SLOT_ORDER = {s["slot_label"]: i for i, s in enumerate(SLOT_DEFINITIONS)}

# Valid day names (ordered Mon–Sat)
DAYS_ORDERED = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

# Regex patterns
_SECTION_HEADER_RE = re.compile(
    r"^===\s*SECTION:\s*(.+?)\s*===\s*$", re.IGNORECASE
)
_OE_HEADER_RE = re.compile(
    r"^===\s*OPEN ELECTIVE", re.IGNORECASE
)
_SLOT_ENTRY_RE = re.compile(
    r"^\s*Slot\s+(I{1,3}V?|IV|V?I{0,3})\s+\([^)]+\):\s*(.+)$", re.IGNORECASE
)
_DAY_RE = re.compile(
    r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday)\s*:\s*$", re.IGNORECASE
)
_OE_ENTRY_RE = re.compile(
    r"^\d+\.\s+(.+?)\s+\|\s+Faculty:\s*(.+?)\s+\|\s+Room:\s*(.+)$"
)
_CLASS_INCHARGE_RE = re.compile(r"^Class Incharge:\s*(.+)$")
_ROOM_RE = re.compile(r"^Room:\s*(.+)$")


def _parse_slot_entry(raw: str) -> Tuple[str, str, str, str]:
    """
    Parse a line like:
      Slot I (09:00-10:00): SNA (Social Network Analysis) | Dr. X | PG-101
    Returns (slot_label, subject_name, faculty, room).
    """
    m = _SLOT_ENTRY_RE.match(raw)
    if not m:
        return ("", "", "", "")
    slot_label = m.group(1).strip().upper()
    rest = m.group(2).strip()
    parts = [p.strip() for p in rest.split("|")]
    subject_name = parts[0] if len(parts) > 0 else ""
    faculty      = parts[1] if len(parts) > 1 else ""
    room         = parts[2] if len(parts) > 2 else ""
    return slot_label, subject_name, faculty, room


def _subject_code(subject_name: str) -> str:
    """Derive a short code from the subject name."""
    name_up = subject_name.upper()
    if "SNA" in name_up or "SOCIAL NETWORK" in name_up:
        return "SNA"
    if "PE-V" in name_up or "DESIGN PATTERNS" in name_up or "INFORMATION RETRIEVAL" in name_up:
        return "PE-V"
    if "OE/PROJECT" in name_up or "OPEN ELECTIVE" in name_up:
        return "OE"
    if "PROJECT WORK STAGE" in name_up:
        return "PROJECT"
    return subject_name[:20].strip()


def parse_timetable(data_dir: Path = DATA_DIR) -> Dict[str, List[Dict[str, Any]]]:
    """
    Read all timetable_*.txt files from data_dir and return a dict with keys:
      sections, slots, subjects, entries, open_electives
    """
    sections: List[Dict[str, Any]]        = []
    subjects: List[Dict[str, Any]]        = []
    entries: List[Dict[str, Any]]         = []
    open_electives: List[Dict[str, Any]]  = []

    timetable_files = sorted(data_dir.glob("timetable_*.txt"))
    if not timetable_files:
        return {
            "sections": sections,
            "slots": SLOT_DEFINITIONS,
            "subjects": subjects,
            "entries": entries,
            "open_electives": open_electives,
        }

    for file_path in timetable_files:
        raw_text = file_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()

        # --- state machine ---
        in_oe_section     = False
        in_section_block  = False
        current_section: Dict[str, Any] = {}
        current_day       = ""
        section_id_counter = len(sections)  # will be assigned on append

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # ── Open Elective block header ───────────────────────────────
            if _OE_HEADER_RE.match(stripped):
                in_oe_section    = True
                in_section_block = False
                continue

            # ── Section block header  ────────────────────────────────────
            m_sec = _SECTION_HEADER_RE.match(stripped)
            if m_sec:
                in_oe_section    = False
                in_section_block = True
                current_section  = {
                    "section":       m_sec.group(1).strip(),
                    "department":    "CSE (Data Science)",
                    "year":          "IV",
                    "semester":      "II",
                    "academic_year": "2026-27",
                    "class_incharge": "",
                    "room":          "",
                }
                section_id_counter = len(sections)
                sections.append(current_section)
                current_day = ""
                continue

            # ── OE entries ───────────────────────────────────────────────
            if in_oe_section:
                m_oe = _OE_ENTRY_RE.match(stripped)
                if m_oe:
                    subject_raw = m_oe.group(1).strip()
                    # strip trailing "(CE)", "(H&S)" etc. into department field
                    dept_match = re.search(r"\(([A-Z&/]+)\)\s*$", subject_raw)
                    dept = dept_match.group(1) if dept_match else "General"
                    subj = re.sub(r"\s*\([A-Z&/]+\)\s*$", "", subject_raw).strip()
                    open_electives.append({
                        "subject_name": subj,
                        "department":   dept,
                        "faculty":      m_oe.group(2).strip(),
                        "room":         m_oe.group(3).strip(),
                    })
                continue

            # ── Inside a section block ───────────────────────────────────
            if in_section_block:
                # Class Incharge
                m_ci = _CLASS_INCHARGE_RE.match(stripped)
                if m_ci:
                    current_section["class_incharge"] = m_ci.group(1).strip()
                    continue

                # Room
                m_room = _ROOM_RE.match(stripped)
                if m_room and not stripped.startswith("No:"):
                    current_section["room"] = m_room.group(1).strip()
                    continue

                # Day header
                m_day = _DAY_RE.match(stripped)
                if m_day:
                    current_day = m_day.group(1).capitalize()
                    continue

                # "No classes scheduled." or "------"
                if current_day and (
                    "no classes" in stripped.lower() or stripped.startswith("---")
                ):
                    continue

                # Slot entry
                if current_day and stripped.lower().startswith("slot"):
                    slot_label, subject_name, faculty, room = _parse_slot_entry(stripped)
                    if slot_label:
                        entries.append({
                            "section":      current_section["section"],
                            "day":          current_day,
                            "slot_label":   slot_label,
                            "subject_code": _subject_code(subject_name),
                            "subject_name": subject_name,
                            "faculty":      faculty,
                            "room":         room,
                        })

    return {
        "sections":       sections,
        "slots":          SLOT_DEFINITIONS,
        "subjects":       subjects,
        "entries":        entries,
        "open_electives": open_electives,
    }
