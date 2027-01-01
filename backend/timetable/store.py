"""SQLite store for class timetables.

Creates and queries five tables:
  timetable_sections, timetable_slots, timetable_subjects (derived),
  timetable_entries, timetable_open_electives
"""

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DATA_DIR, SQLITE_DB_PATH, STORAGE_DIR
from backend.timetable.parser import parse_timetable

# ---------------------------------------------------------------------------
# Time / slot / section alias maps for natural-language query resolution
# ---------------------------------------------------------------------------

# Maps hour strings students commonly say → slot label
TIME_TO_SLOT: Dict[str, str] = {
    "9": "I",   "09": "I",   "9:00": "I",  "9 am": "I",  "9am": "I",
    "10": "II", "10:00": "II", "10 am": "II", "10am": "II",
    "11": "III","11:00": "III","11 am": "III","11am": "III","11:10": "III",
    "12": "IV", "12:00": "IV","12 pm": "IV","12pm": "IV","noon": "IV",
    "1":  "V",  "13": "V",   "1:00": "V",  "1 pm": "V",  "1pm": "V",
    "2":  "VI", "14": "VI",  "2:00": "VI", "2 pm": "VI", "2pm": "VI",
    "3":  "VI", "15": "VI",  "3:00": "VI", "3 pm": "VI", "3pm": "VI",
}

SECTION_ALIASES: Dict[str, str] = {
    "csd-a": "IV CSD-A", "csda": "IV CSD-A", "csd a": "IV CSD-A",
    "section a": "IV CSD-A", "a section": "IV CSD-A", "sec a": "IV CSD-A",
    "iv csd-a": "IV CSD-A", "4th csd-a": "IV CSD-A",
    "csd-b": "IV CSD-B", "csdb": "IV CSD-B", "csd b": "IV CSD-B",
    "section b": "IV CSD-B", "b section": "IV CSD-B", "sec b": "IV CSD-B",
    "iv csd-b": "IV CSD-B", "4th csd-b": "IV CSD-B",
    "csd-c": "IV CSD-C", "csdc": "IV CSD-C", "csd c": "IV CSD-C",
    "section c": "IV CSD-C", "c section": "IV CSD-C", "sec c": "IV CSD-C",
    "iv csd-c": "IV CSD-C", "4th csd-c": "IV CSD-C",
}

DAY_ALIASES: Dict[str, str] = {
    "mon": "Monday",    "monday": "Monday",
    "tue": "Tuesday",   "tuesday": "Tuesday",
    "wed": "Wednesday", "wednesday": "Wednesday",
    "thu": "Thursday",  "thursday": "Thursday",
    "fri": "Friday",    "friday": "Friday",
    "sat": "Saturday",  "saturday": "Saturday",
}


def resolve_section(text: str) -> Optional[str]:
    """Return canonical section name from free text, or None."""
    t = text.lower()
    for alias, canonical in sorted(SECTION_ALIASES.items(), key=lambda x: -len(x[0])):
        if alias in t:
            return canonical
    return None


def resolve_day(text: str) -> Optional[str]:
    """Return canonical day name from free text, or None."""
    t = text.lower()
    for alias, canonical in DAY_ALIASES.items():
        if alias in t:
            return canonical
    return None


def resolve_slot(text: str) -> Optional[str]:
    """Return canonical slot label from free text, or None."""
    t = text.lower()
    # Roman numeral slot mentions: "slot iii", "period 3"
    roman_map = {"i": "I", "ii": "II", "iii": "III", "iv": "IV", "v": "V", "vi": "VI"}
    m_roman = __import__("re").search(r"\bslot\s+(i{1,3}v?|iv|v?i{0,3})\b", t)
    if m_roman:
        label = m_roman.group(1).upper()
        if label in roman_map.values():
            return label
    m_period = __import__("re").search(r"\bperiod\s+(\d)\b", t)
    if m_period:
        period_to_slot = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V", "6": "VI"}
        return period_to_slot.get(m_period.group(1))
    # Time-based: "11 am", "11:00", "9", etc.
    for token, slot in sorted(TIME_TO_SLOT.items(), key=lambda x: -len(x[0])):
        if token in t:
            return slot
    return None


# ---------------------------------------------------------------------------
# TimetableStore
# ---------------------------------------------------------------------------

class TimetableStore:
    """Manages timetable tables in campus.db and provides query methods."""

    def __init__(self, db_path: Path = SQLITE_DB_PATH) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # ── Build ────────────────────────────────────────────────────────────

    def build_timetable_db(self, data_dir: Path = DATA_DIR) -> Dict[str, int]:
        """Create and populate all timetable tables. Returns row counts."""
        parsed = parse_timetable(data_dir)
        sections       = parsed["sections"]
        slots          = parsed["slots"]
        entries        = parsed["entries"]
        open_electives = parsed["open_electives"]

        with self._connect() as conn:
            cur = conn.cursor()
            cur.executescript("""
                DROP TABLE IF EXISTS timetable_entries;
                DROP TABLE IF EXISTS timetable_open_electives;
                DROP TABLE IF EXISTS timetable_slots;
                DROP TABLE IF EXISTS timetable_sections;

                CREATE TABLE timetable_sections (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    section       TEXT NOT NULL,
                    department    TEXT NOT NULL,
                    year          TEXT NOT NULL,
                    semester      TEXT NOT NULL,
                    academic_year TEXT NOT NULL,
                    class_incharge TEXT NOT NULL,
                    room          TEXT NOT NULL
                );

                CREATE TABLE timetable_slots (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot_label  TEXT NOT NULL,
                    start_time  TEXT NOT NULL,
                    end_time    TEXT NOT NULL
                );

                CREATE TABLE timetable_entries (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    section_id    INTEGER NOT NULL REFERENCES timetable_sections(id),
                    section       TEXT NOT NULL,
                    day           TEXT NOT NULL,
                    slot_label    TEXT NOT NULL,
                    slot_id       INTEGER REFERENCES timetable_slots(id),
                    subject_code  TEXT,
                    subject_name  TEXT,
                    faculty       TEXT,
                    room          TEXT
                );

                CREATE TABLE timetable_open_electives (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_name  TEXT NOT NULL,
                    department    TEXT NOT NULL,
                    faculty       TEXT NOT NULL,
                    room          TEXT NOT NULL
                );
            """)

            # Insert sections
            cur.executemany(
                """INSERT INTO timetable_sections
                   (section, department, year, semester, academic_year, class_incharge, room)
                   VALUES (:section, :department, :year, :semester,
                           :academic_year, :class_incharge, :room)""",
                sections,
            )

            # Insert slots
            cur.executemany(
                """INSERT INTO timetable_slots (slot_label, start_time, end_time)
                   VALUES (:slot_label, :start_time, :end_time)""",
                slots,
            )

            # Build lookup maps from DB for FK resolution
            sec_id_map  = {r["section"]: r["id"]
                           for r in conn.execute("SELECT id, section FROM timetable_sections")}
            slot_id_map = {r["slot_label"]: r["id"]
                           for r in conn.execute("SELECT id, slot_label FROM timetable_slots")}

            # Enrich entries with FKs
            enriched_entries = []
            for e in entries:
                enriched_entries.append({
                    **e,
                    "section_id": sec_id_map.get(e["section"]),
                    "slot_id":    slot_id_map.get(e["slot_label"]),
                })

            cur.executemany(
                """INSERT INTO timetable_entries
                   (section_id, section, day, slot_label, slot_id,
                    subject_code, subject_name, faculty, room)
                   VALUES (:section_id, :section, :day, :slot_label, :slot_id,
                           :subject_code, :subject_name, :faculty, :room)""",
                enriched_entries,
            )

            cur.executemany(
                """INSERT INTO timetable_open_electives
                   (subject_name, department, faculty, room)
                   VALUES (:subject_name, :department, :faculty, :room)""",
                open_electives,
            )

            conn.commit()

        return {
            "timetable_sections":       len(sections),
            "timetable_slots":          len(slots),
            "timetable_entries":        len(entries),
            "timetable_open_electives": len(open_electives),
        }

    # ── Query helpers ────────────────────────────────────────────────────

    def get_section_schedule(
        self,
        section: str,
        day: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Full schedule for a section (all days), or a single day if provided.
        Returns rows ordered by day (Mon–Sat) then slot order.
        """
        day_order = {d: i for i, d in enumerate(
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        )}
        slot_order = {"I": 0, "II": 1, "BREAK": 2, "III": 3, "LUNCH": 4,
                      "IV": 5, "V": 6, "VI": 7}

        with self._connect() as conn:
            if day:
                rows = conn.execute(
                    """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                              te.subject_code, te.subject_name, te.faculty, te.room
                       FROM timetable_entries te
                       LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                       WHERE LOWER(te.section) = LOWER(?)
                         AND LOWER(te.day) = LOWER(?)""",
                    (section, day),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                              te.subject_code, te.subject_name, te.faculty, te.room
                       FROM timetable_entries te
                       LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                       WHERE LOWER(te.section) = LOWER(?)""",
                    (section,),
                ).fetchall()

        result = [dict(r) for r in rows]
        result.sort(key=lambda r: (
            day_order.get(r["day"], 99),
            slot_order.get(r["slot_label"], 99),
        ))
        return result

    def get_slot(
        self,
        section: str,
        day: str,
        slot_label: str,
    ) -> Optional[Dict[str, Any]]:
        """What is happening for a section on a specific day at a specific slot?"""
        with self._connect() as conn:
            row = conn.execute(
                """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                          te.subject_code, te.subject_name, te.faculty, te.room
                   FROM timetable_entries te
                   LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                   WHERE LOWER(te.section)    = LOWER(?)
                     AND LOWER(te.day)        = LOWER(?)
                     AND UPPER(te.slot_label) = UPPER(?)""",
                (section, day, slot_label),
            ).fetchone()
        return dict(row) if row else None

    def find_faculty_schedule(self, faculty_name: str) -> List[Dict[str, Any]]:
        """All slots across all sections where a faculty member appears."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                          te.subject_name, te.faculty, te.room
                   FROM timetable_entries te
                   LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                   WHERE LOWER(te.faculty) LIKE LOWER(?)
                   ORDER BY te.section, te.day, te.slot_label""",
                (f"%{faculty_name}%",),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_subject_slots(
        self,
        subject_query: str,
        section: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """All slots where a subject (by name or code) is scheduled."""
        with self._connect() as conn:
            if section:
                rows = conn.execute(
                    """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                              te.subject_name, te.faculty, te.room
                       FROM timetable_entries te
                       LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                       WHERE (LOWER(te.subject_name) LIKE LOWER(?)
                              OR LOWER(te.subject_code) LIKE LOWER(?))
                         AND LOWER(te.section) = LOWER(?)
                       ORDER BY te.day, te.slot_label""",
                    (f"%{subject_query}%", f"%{subject_query}%", section),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT te.section, te.day, te.slot_label, ts.start_time, ts.end_time,
                              te.subject_name, te.faculty, te.room
                       FROM timetable_entries te
                       LEFT JOIN timetable_slots ts ON te.slot_id = ts.id
                       WHERE LOWER(te.subject_name) LIKE LOWER(?)
                          OR LOWER(te.subject_code) LIKE LOWER(?)
                       ORDER BY te.section, te.day, te.slot_label""",
                    (f"%{subject_query}%", f"%{subject_query}%"),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_open_electives(self) -> List[Dict[str, Any]]:
        """All Open Elective-II options with faculty and room."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT subject_name, department, faculty, room FROM timetable_open_electives"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_section_info(self, section: str) -> Optional[Dict[str, Any]]:
        """Section master info (incharge, room, etc.)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM timetable_sections WHERE LOWER(section) = LOWER(?)",
                (section,),
            ).fetchone()
        return dict(row) if row else None

    def format_schedule_text(
        self,
        rows: List[Dict[str, Any]],
        section: str,
        day: Optional[str] = None,
    ) -> str:
        """Convert schedule rows into a compact plain-text block for the LLM context."""
        if not rows:
            if day:
                return f"No classes scheduled for {section} on {day}."
            return f"No schedule found for {section}."

        lines = []
        current_day = None
        for r in rows:
            if r["day"] != current_day:
                current_day = r["day"]
                lines.append(f"\n{current_day}:")
            time_str = ""
            if r.get("start_time") and r.get("end_time"):
                time_str = f" ({r['start_time']} - {r['end_time']})"
            faculty_str = f" | Faculty: {r['faculty']}" if r.get("faculty") else ""
            room_str    = f" | Room: {r['room']}"        if r.get("room") else ""
            lines.append(
                f"  Slot {r['slot_label']}{time_str}: "
                f"{r.get('subject_name', '—')}"
                f"{faculty_str}{room_str}"
            )
        header = f"Timetable — {section}"
        if day:
            header += f" | {day}"
        return header + "\n" + "\n".join(lines)
