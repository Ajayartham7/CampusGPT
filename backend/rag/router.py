"""Query router dispatching queries to structured SQLite lookups and/or Hybrid RAG."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.structured.store import StructuredStore
from backend.timetable.store import TimetableStore, resolve_section, resolve_day, resolve_slot

ROUTE_NUM_RE = re.compile(r"\b(?:route|bus)\s*(?:no\.?|number|#)?\s*(\d{1,2})\b", re.I)
YEAR_RE = re.compile(r"\b(202[1-6])(?:-(\d{2}))?\b")
SALARY_LAKHS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|l)\b", re.I)

BUS_KEYWORDS = ("bus", "route", "driver", "stop", "pickup", "transport", "rtc", "timings")
PLACEMENT_KEYWORDS = (
    "placement", "placements", "package", "salary", "ctc", "lpa", "recruiter",
    "recruited", "company", "companies", "internship", "stipend", "offer", "offers",
    "google", "amazon", "infosys", "commvault", "tcs", "cognizant", "accenture",
    "oracle", "capgemini", "microsoft", "wipro", "deloitte", "paypal", "goldman",
)
COURSE_KEYWORDS = ("intake", "seats", "seat", "b.tech", "btech", "m.tech", "mtech", "courses offered", "branches")
TIMETABLE_KEYWORDS = (
    "timetable", "time table", "time-table", "schedule", "class schedule",
    "slot", "period", "csd-a", "csd-b", "csd-c",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "iv year", "4th year", "fourth year",
    "section a", "section b", "section c",
    "what class", "which subject", "which period", "open elective",
    "oe-ii", "oe2", "pe-v", "pe-iv", "sna", "design patterns",
    "project work stage",
)
FACULTY_KEYWORDS = (
    "hod", "head of department", "head of the department", "dean", "associate dean",
    "principal", "vice principal", "vice-principal", "director", "chairman",
    "governing body", "academic council", "academic committee", "board of studies",
    "bos", "faculty", "professor", "dr.", "prof.",
)

# Plain-text keywords checked with simple `in` (avoids word-boundary issues with dots)
FACULTY_KEYWORDS_PLAIN = ("dr.", "prof.")
# Remaining keywords use word-boundary regex
FACULTY_KEYWORDS_REGEX = tuple(k for k in FACULTY_KEYWORDS if k not in FACULTY_KEYWORDS_PLAIN)

# Map common placement year references (e.g. "placements 2026" -> academic_year "2025-26")
PLACEMENT_YEAR_ALIAS = {
    "2026": "2025-26",
    "2025": "2024-25",
    "2024": "2023-24",
    "2023": "2022-23",
    "2022": "2021-22",
}


@dataclass
class RoutePlan:
    intent: str  # "bus", "placements", "courses", "faculty", "general"
    structured_context: str = ""
    structured_sources: List[Dict[str, str]] = field(default_factory=list)
    doc_type_hint: Optional[str] = None
    use_rag: bool = True


class QueryRouter:
    """Routes incoming student queries to deterministic SQLite tools and/or Hybrid RAG."""

    def __init__(self, structured_store: Optional[StructuredStore] = None) -> None:
        self.store = structured_store or StructuredStore()
        self.tt_store = TimetableStore()

    def route(self, query: str) -> RoutePlan:
        q_lower = query.lower()

        # BUG-05 fix: use plain `in` for keywords with dots (dr., prof.)
        # and word-boundary regex for the rest
        def _matches_faculty(q: str) -> bool:
            if any(k in q for k in FACULTY_KEYWORDS_PLAIN):
                return True
            return any(re.search(rf"\b{re.escape(k)}\b", q) for k in FACULTY_KEYWORDS_REGEX)

        if any(re.search(rf"\b{re.escape(k)}\b", q_lower) for k in BUS_KEYWORDS):
            return self._handle_bus(query, q_lower)
        if any(re.search(rf"\b{re.escape(k)}\b", q_lower) for k in COURSE_KEYWORDS):
            return self._handle_courses(query, q_lower)
        if any(re.search(rf"\b{re.escape(k)}\b", q_lower) for k in PLACEMENT_KEYWORDS):
            return self._handle_placements(query, q_lower)
        if any(k in q_lower for k in TIMETABLE_KEYWORDS):
            return self._handle_timetable(query, q_lower)
        if _matches_faculty(q_lower):
            return self._handle_faculty(query, q_lower)

        return RoutePlan(intent="general", use_rag=True)

    def _handle_bus(self, query: str, q_lower: str) -> RoutePlan:
        lines: List[str] = []
        m_route = ROUTE_NUM_RE.search(query)
        if m_route:
            rnum = int(m_route.group(1))
            row = self.store.find_bus_by_route(rnum)
            if row:
                lines.append(
                    f"Route {row['route_number']} | Driver: {row['driver_name']} | "
                    f"Phone: {row['phone']} | Stops: {row['stops_raw']}"
                )
        else:
            # BUG-04 fix: use original query for LIKE matching instead of splitting
            # into individual tokens which breaks multi-word stop names like "L B Nagar"
            stopwords = {
                "which", "bus", "buses", "route", "routes", "goes", "go", "to", "from",
                "passing", "through", "near", "stop", "stops", "college", "cvr", "is",
                "there", "any", "for", "the", "a", "an", "what", "when", "time", "driver",
                "phone", "number", "in", "on", "at", "of",
            }
            tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_lower) if t not in stopwords and len(t) >= 3]
            matched_routes: Dict[int, Dict[str, Any]] = {}
            # First try full multi-word stop phrase matching via the original query
            # Extract candidate phrases (2–3 consecutive non-stopword tokens)
            all_tokens = re.findall(r"[a-zA-Z0-9]+", q_lower)
            phrases = set()
            for i, tok in enumerate(all_tokens):
                if tok in stopwords:
                    continue
                phrases.add(tok)
                if i + 1 < len(all_tokens) and all_tokens[i + 1] not in stopwords:
                    phrases.add(f"{tok} {all_tokens[i + 1]}")
                if i + 2 < len(all_tokens) and all_tokens[i + 1] not in stopwords and all_tokens[i + 2] not in stopwords:
                    phrases.add(f"{tok} {all_tokens[i + 1]} {all_tokens[i + 2]}")
            for phrase in sorted(phrases, key=len, reverse=True):  # longest first for precision
                if len(phrase) < 3:
                    continue
                for r in self.store.find_buses_by_stop(phrase):
                    matched_routes[r["route_number"]] = r
            for r in sorted(matched_routes.values(), key=lambda x: x["route_number"])[:15]:
                lines.append(
                    f"Route {r['route_number']} | Driver: {r['driver_name']} | "
                    f"Phone: {r['phone']} | Stops: {r['stops_raw']}"
                )

        if lines:
            return RoutePlan(
                intent="bus",
                structured_context="STRUCTURED BUS ROUTE RESULTS:\n" + "\n".join(lines),
                structured_sources=[{"source": "Bus Routes (Structured DB)", "section": "College Bus Routes"}],
                doc_type_hint="transport",
                use_rag=True,  # Keep RAG for late bus / RTC / in-charge details
            )
        return RoutePlan(intent="bus", doc_type_hint="transport", use_rag=True)

    def _handle_placements(self, query: str, q_lower: str) -> RoutePlan:
        academic_year: Optional[str] = None
        m_yr = YEAR_RE.search(query)
        if m_yr:
            if m_yr.group(2):
                academic_year = f"{m_yr.group(1)}-{m_yr.group(2)}"
            else:
                academic_year = PLACEMENT_YEAR_ALIAS.get(m_yr.group(1), m_yr.group(1))

        # BUG-03 fix: when no year mentioned, default to the most recent year
        if academic_year is None:
            academic_year = self.store.get_latest_placement_year()

        min_salary: Optional[int] = None
        m_sal = SALARY_LAKHS_RE.search(query)
        if m_sal:
            min_salary = int(float(m_sal.group(1)) * 100000)

        company_filter: Optional[str] = None
        known_companies = [
            "google", "amazon", "infosys", "commvault", "tcs", "cognizant", "accenture",
            "oracle", "capgemini", "microsoft", "wipro", "deloitte", "paypal", "goldman",
            "servicenow", "walmart", "j.p. morgan", "morgan stanley", "cadence", "synopsys",
            "deutsche bank", "hcl", "verisk", "opentext", "open text",
        ]
        for comp in known_companies:
            if comp in q_lower:
                company_filter = comp
                break

        res = self.store.query_placements(
            academic_year=academic_year,
            company=company_filter,
            min_salary_inr=min_salary,
            limit=25,
        )

        lines: List[str] = []
        if res["summaries"]:
            lines.append("Placement Summaries:")
            for s in res["summaries"]:
                lines.append(f"- [{s['academic_year']}] {s['summary_text']}")
        if res["offers"]:
            lines.append("Company Offers:")
            for o in res["offers"]:
                intern = f" | Internship: {o['internship']}" if o["internship"] else ""
                lines.append(
                    f"- [{o['academic_year']}] {o['company']}: {o['selected_count']} selected | "
                    f"Salary: {o['salary_raw']}{intern}"
                )

        if lines:
            return RoutePlan(
                intent="placements",
                structured_context="STRUCTURED PLACEMENT RESULTS:\n" + "\n".join(lines),
                structured_sources=[{"source": "Placements (Structured DB)", "section": academic_year or "Multi-Year"}],
                doc_type_hint="placements",
                use_rag=True,
            )
        return RoutePlan(intent="placements", doc_type_hint="placements", use_rag=True)

    def _handle_courses(self, query: str, q_lower: str) -> RoutePlan:
        level = None
        if "b.tech" in q_lower or "btech" in q_lower:
            level = "B.Tech"
        elif "m.tech" in q_lower or "mtech" in q_lower:
            level = "M.Tech"

        rows = self.store.query_courses(degree_level=level)
        if not rows:
            return RoutePlan(intent="courses", doc_type_hint="academics", use_rag=True)

        total = sum(r["intake_seats"] for r in rows)
        lines = [f"- {r['degree_level']} | {r['programme']}: {r['intake_seats']} seats" for r in rows]
        lines.append(f"Total Intake ({level or 'B.Tech + M.Tech'}): {total} seats")

        return RoutePlan(
            intent="courses",
            structured_context="STRUCTURED COURSE INTAKE RESULTS:\n" + "\n".join(lines),
            structured_sources=[{"source": "Academics (Structured DB)", "section": "Courses Offered"}],
            doc_type_hint="academics",
            use_rag=True,
        )

    def _handle_faculty(self, query: str, q_lower: str) -> RoutePlan:
        dept_map = {
            "civil": "Civil",
            "csbs": "CSBS",
            "ai&ml": "AI&ML",
            "aiml": "AI&ML",
            "cyber security": "Cyber Security",
            "data science": "Data Science",
            "cse": "CSE",
            "ece": "ECE",
            "eee": "EEE",
            "eie": "EIE",
            "mechanical": "Mechanical",
            "mech": "Mechanical",
            "h&s": "Humanities",
            "it": "Information Technology",
        }
        dept_query = None
        for k, v in dept_map.items():
            if re.search(rf"\b{re.escape(k)}\b", q_lower):
                dept_query = v
                break

        role_query = None
        # BUG-01 & BUG-02 fix: added "principal", "vice principal", "director" to role extraction
        for role_kw in (
            "governing body", "academic council", "academic committee", "board of studies",
            "associate dean", "vice principal", "vice-principal", "principal", "director",
            "hod", "head",
        ):
            if role_kw in q_lower:
                role_query = "Head" if role_kw == "hod" else role_kw
                break

        rows = self.store.query_faculty(
            department_query=dept_query,
            role_or_committee_query=role_query,
            limit=25,
        )
        if not rows:
            return RoutePlan(intent="faculty", doc_type_hint="governance", use_rag=True)

        lines = []
        for r in rows:
            email = f" | Email: {r['email']}" if r["email"] else ""
            dept = f" | Dept: {r['department']}" if r["department"] else ""
            lines.append(f"- {r['name']} | {r['role']} ({r['committee']}){dept}{email}")

        return RoutePlan(
            intent="faculty",
            structured_context="STRUCTURED FACULTY & GOVERNANCE RESULTS:\n" + "\n".join(lines),
            structured_sources=[{"source": "Governance & Leadership (Structured DB)", "section": role_query or dept_query or "Directory"}],
            doc_type_hint="governance",
            use_rag=True,
        )

    def _handle_timetable(self, query: str, q_lower: str) -> RoutePlan:
        """Handle timetable queries using TimetableStore for exact slot/day lookups."""
        section  = resolve_section(q_lower)
        day      = resolve_day(q_lower)
        slot     = resolve_slot(q_lower)

        lines: List[str] = []
        sources = [{"source": "Timetable (Structured DB)", "section": "IV Year CSE Data Science"}]

        # ── Open Elective query ──────────────────────────────────────────
        if any(k in q_lower for k in ("open elective", "oe-ii", "oe2", "elective option")):
            oe_rows = self.tt_store.get_open_electives()
            if oe_rows:
                lines.append("OPEN ELECTIVE-II (OE-II) OPTIONS:")
                for oe in oe_rows:
                    lines.append(
                        f"- {oe['subject_name']} ({oe['department']}) | "
                        f"Faculty: {oe['faculty']} | Room: {oe['room']}"
                    )
                return RoutePlan(
                    intent="timetable",
                    structured_context="\n".join(lines),
                    structured_sources=sources,
                    doc_type_hint="timetable",
                    use_rag=True,
                )

        # ── Specific slot lookup: section + day + slot ───────────────────
        if section and day and slot:
            row = self.tt_store.get_slot(section, day, slot)
            if row:
                time_str = ""
                if row.get("start_time") and row.get("end_time"):
                    time_str = f" ({row['start_time']} - {row['end_time']})"
                lines.append(
                    f"TIMETABLE SLOT RESULT:\n"
                    f"Section: {section} | Day: {day} | Slot {slot}{time_str}\n"
                    f"Subject: {row.get('subject_name', 'N/A')}\n"
                    f"Faculty: {row.get('faculty', 'N/A')}\n"
                    f"Room: {row.get('room', 'N/A')}"
                )
            else:
                lines.append(
                    f"No class scheduled for {section} on {day} at Slot {slot}."
                )
            return RoutePlan(
                intent="timetable",
                structured_context="\n".join(lines),
                structured_sources=sources,
                doc_type_hint="timetable",
                use_rag=False,
            )

        # ── Day schedule: section + day ──────────────────────────────────
        if section and day:
            rows = self.tt_store.get_section_schedule(section, day)
            context = self.tt_store.format_schedule_text(rows, section, day)
            return RoutePlan(
                intent="timetable",
                structured_context=context,
                structured_sources=sources,
                doc_type_hint="timetable",
                use_rag=False,
            )

        # ── Full week: section only ───────────────────────────────────────
        if section and not day:
            rows = self.tt_store.get_section_schedule(section)
            context = self.tt_store.format_schedule_text(rows, section)
            return RoutePlan(
                intent="timetable",
                structured_context=context,
                structured_sources=sources,
                doc_type_hint="timetable",
                use_rag=False,
            )

        # ── Subject query: which slots has SNA / PE-V / Project Work? ────
        subject_map = {
            "sna": "SNA", "social network": "SNA",
            "pe-v": "PE-V", "pe v": "PE-V", "design patterns": "PE-V",
            "information retrieval": "PE-V", "irs": "PE-V",
            "project work": "PROJECT", "project work stage": "PROJECT",
            "oe": "OE", "open elective": "OE",
        }
        subject_query: Optional[str] = None
        for kw, code in subject_map.items():
            if kw in q_lower:
                subject_query = code
                break

        if subject_query:
            subj_rows = self.tt_store.find_subject_slots(subject_query, section=section)
            if subj_rows:
                lines.append(f"TIMETABLE — Slots for '{subject_query}':")
                for r in subj_rows[:20]:
                    time_str = f" ({r['start_time']} - {r['end_time']})" if r.get("start_time") else ""
                    lines.append(
                        f"- {r['section']} | {r['day']} | Slot {r['slot_label']}{time_str} | "
                        f"{r.get('subject_name', '')} | Faculty: {r.get('faculty', '')} | "
                        f"Room: {r.get('room', '')}"
                    )
            else:
                lines.append(f"No timetable entries found for '{subject_query}'.")
            return RoutePlan(
                intent="timetable",
                structured_context="\n".join(lines),
                structured_sources=sources,
                doc_type_hint="timetable",
                use_rag=True,
            )

        # ── Fallback: day only (no section) → show all 3 sections ────────
        if day and not section:
            all_lines = [f"TIMETABLE — All Sections on {day}:"]
            for sec in ("IV CSD-A", "IV CSD-B", "IV CSD-C"):
                rows = self.tt_store.get_section_schedule(sec, day)
                if rows:
                    all_lines.append(f"\n{sec}:")
                    for r in rows:
                        time_str = f" ({r['start_time']}-{r['end_time']})" if r.get("start_time") else ""
                        all_lines.append(
                            f"  Slot {r['slot_label']}{time_str}: "
                            f"{r.get('subject_name','—')} | "
                            f"{r.get('faculty','')}"
                        )
            return RoutePlan(
                intent="timetable",
                structured_context="\n".join(all_lines),
                structured_sources=sources,
                doc_type_hint="timetable",
                use_rag=False,
            )

        # ── No structured result — let RAG handle it ─────────────────────
        return RoutePlan(intent="timetable", doc_type_hint="timetable", use_rag=True)
