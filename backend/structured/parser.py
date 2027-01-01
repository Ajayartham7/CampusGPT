"""Parsers for semi-structured and tabular data in rag_data_clean/."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import DATA_DIR

# --- Bus Routes Parser ---
BUS_LINE_RE = re.compile(
    r"^Route\s+(\d+)\s*\|\s*Driver:\s*(.+?)\s*\|\s*Phone:\s*([0-9/\s]+?)\s*\|\s*(.+)$"
)
TIME_RE = re.compile(r"\b(\d{1,2}[:.]\d{2}\s*(?:AM|PM|am|pm))\b")


def parse_bus_routes(data_dir: Path = DATA_DIR) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse bus_routes.txt into route records and normalized stop records."""
    path = data_dir / "bus_routes.txt"
    if not path.exists():
        return [], []

    routes: List[Dict[str, Any]] = []
    stops: List[Dict[str, Any]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        m = BUS_LINE_RE.match(line.strip())
        if not m:
            continue
        route_num = int(m.group(1))
        driver = m.group(2).strip()
        phone = m.group(3).strip()
        stops_raw = m.group(4).strip()

        time_match = TIME_RE.search(stops_raw)
        start_time = time_match.group(1).strip() if time_match else None

        routes.append(
            {
                "route_number": route_num,
                "driver_name": driver,
                "phone": phone,
                "start_time": start_time,
                "stops_raw": stops_raw,
            }
        )

        if "not listed" in stops_raw.lower():
            continue

        raw_parts = [p.strip() for p in stops_raw.split(" - ") if p.strip()]
        order = 1
        for part in raw_parts:
            cleaned = TIME_RE.sub("", part).strip(" ()-")
            if not cleaned:
                continue
            stops.append(
                {
                    "route_number": route_num,
                    "stop_order": order,
                    "stop_name": cleaned,
                }
            )
            order += 1

    return routes, stops


# --- Placements Parser ---
def _parse_inr(text: str) -> Optional[int]:
    """Convert Indian number string like '55,00,000' or '45,64,000' to integer INR."""
    m = re.search(r"(?:Rs\.?\s*)?([\d,]+)", text)
    if not m:
        return None
    digits = m.group(1).replace(",", "")
    if not digits.isdigit():
        return None
    val = int(digits)
    # Ignore tiny numbers like '1' or '6'
    return val if val >= 10000 else None


def parse_placements(data_dir: Path = DATA_DIR) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse placements.txt into yearly summaries and company-wise offer rows."""
    path = data_dir / "placements.txt"
    if not path.exists():
        path = data_dir / "placements (1).txt"
    if not path.exists():
        return [], []

    text = path.read_text(encoding="utf-8")
    summaries: List[Dict[str, Any]] = []
    offers: List[Dict[str, Any]] = []

    current_year = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("=== PLACEMENTS "):
            m = re.search(r"\(ACADEMIC YEAR (\d{4}-\d{2})", line)
            current_year = m.group(1) if m else line
            continue

        if line.startswith("=== HISTORICAL"):
            current_year = "historical"
            continue

        if not current_year or current_year == "historical":
            if current_year == "historical" and line.startswith("- "):
                m = re.match(r"^- (\d{4}-\d{2}).*?:\s*(.+)$", line)
                if m:
                    summaries.append({"academic_year": m.group(1), "summary_text": m.group(2)})
            continue

        # Capture summary lines
        if line.startswith(("Total Placements:", "Table Total:", "Companies Visited:", "Highest Package:")):
            summaries.append({"academic_year": current_year, "summary_text": line})
            continue

        # Format 1 (2025-26 bullets): "- Google: 1 | Rs. 55,00,000 | Internship ..."
        if line.startswith("- ") and "|" in line and not line.startswith("- Volume Recruiters:"):
            parts = [p.strip() for p in line[2:].split("|")]
            if len(parts) >= 2 and ":" in parts[0]:
                comp_part, count_part = parts[0].rsplit(":", 1)
                count_m = re.search(r"\d+", count_part)
                selected = int(count_m.group()) if count_m else None
                salary_raw = parts[1]
                internship = parts[2] if len(parts) > 2 else None
                # BUG-08 fix: apply currency guard in Format 1 same as Format 2
                _FOREIGN_CURRENCY = ("EUR", "USD", "$", "€", "GBP")
                salary_inr = (
                    _parse_inr(salary_raw)
                    if not any(c in salary_raw for c in _FOREIGN_CURRENCY)
                    else None
                )
                offers.append(
                    {
                        "academic_year": current_year,
                        "company": comp_part.strip(),
                        "selected_count": selected,
                        "salary_inr": salary_inr,
                        "salary_raw": salary_raw,
                        "internship": internship,
                    }
                )
            continue

        # Format 2 (2024-25 & 2023-24 tables): "Company | Selected | Salary | Internship"
        if "|" in line and not line.startswith("Company |"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3 and parts[1].isdigit():
                offers.append(
                    {
                        "academic_year": current_year,
                        "company": parts[0],
                        "selected_count": int(parts[1]),
                        "salary_inr": _parse_inr(parts[2]) if "EUR" not in parts[2] else None,
                        "salary_raw": parts[2],
                        "internship": parts[3] if len(parts) > 3 and parts[3] else None,
                    }
                )

    return summaries, offers


# --- Courses Parser ---
def parse_courses(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """Parse B.Tech and M.Tech seat intakes from academics.txt."""
    path = data_dir / "academics.txt"
    if not path.exists():
        return []

    courses: List[Dict[str, Any]] = []
    level = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("B.Tech. Programmes"):
            level = "B.Tech"
            continue
        if line.startswith("M.Tech. Programmes"):
            level = "M.Tech"
            continue
        if line.startswith("Ph.D. Programmes") or line.startswith("B.Tech. with Minor"):
            level = ""
            continue
        if level and line.startswith("- ") and ":" in line:
            m = re.match(r"^- (.+?):\s*(\d+)\s*seats", line)
            if m:
                courses.append(
                    {
                        "degree_level": level,
                        "programme": m.group(1).strip(),
                        "intake_seats": int(m.group(2)),
                    }
                )
    return courses


# --- Faculty & Governance Parser ---
def parse_faculty_governance(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """Parse leadership, HoDs, Associate Deans, and committee members."""
    records: List[Dict[str, Any]] = []

    gov_path = data_dir / "governance_and_leadership.txt"
    if gov_path.exists():
        text = gov_path.read_text(encoding="utf-8")
        current_section = ""
        current_subsection = ""
        current_person: Optional[Dict[str, Any]] = None

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("=== ") and line.endswith(" ==="):
                if current_person:
                    records.append(current_person)
                    current_person = None  # BUG-07 fix: always reset on new section
                current_section = line.strip("= ").strip()
                current_subsection = ""
                continue
            if line.startswith("--- ") and line.endswith(" ---"):
                if current_person:          # BUG-07 fix: also reset on new subsection
                    records.append(current_person)
                    current_person = None
                current_subsection = line.strip("- ").strip()
                continue

            # Associate Deans numbered blocks
            if current_section == "ASSOCIATE DEANS":
                m = re.match(r"^\d+\.\s+(.+?):\s*(.+)$", line)
                if m:
                    if current_person:
                        records.append(current_person)
                    current_person = {
                        "name": m.group(2).strip(),
                        "role": m.group(1).strip(),
                        "committee": "Associate Deans",
                        "department": "",
                        "email": "",
                        "details": "",
                    }
                elif current_person:
                    if line.startswith("Email:"):
                        current_person["email"] = line.replace("Email:", "").strip()
                    elif line.startswith(("Qualifications:", "Profile:")):
                        current_person["details"] = (current_person["details"] + " " + line).strip()
                continue

            # Numbered committee members (Governing Body, Academic Committee, Academic Council)
            m_num = re.match(r"^\d+\.\s+(.+)$", line)
            if m_num and current_section in {"GOVERNING BODY", "ACADEMIC COMMITTEE", "ACADEMIC COUNCIL"}:
                entry = m_num.group(1).strip()
                if " - " in entry:
                    name_part, role_part = entry.rsplit(" - ", 1)
                else:
                    name_part, role_part = entry, "Member"

                # BUG-06 fix: extract additional roles embedded after "&" in the name
                # e.g. "Dr. K. Ramamohan Reddy, Professor of CE & Principal, CVRCE"
                # promotes "Principal" as a secondary role column value
                name_clean = name_part.split(",")[0].strip()
                promoted_role = role_part.strip()
                if "&" in name_part:
                    # find role-like word after "&"
                    after_amp = name_part.split("&", 1)[1].strip()
                    embedded = after_amp.split(",")[0].strip()
                    if any(kw in embedded.lower() for kw in ("principal", "director", "vice principal", "dean")):
                        promoted_role = embedded  # use the embedded role instead of "Member Secretary"

                records.append(
                    {
                        "name": name_clean,
                        "role": promoted_role,
                        "committee": current_section.title(),
                        "department": current_subsection,
                        "email": "",
                        "details": entry,
                    }
                )
                continue

            # Board of Studies bullet entries
            if line.startswith("- ") and current_subsection:
                entry = line[2:].strip()
                if " - " in entry:
                    names_part, role_part = entry.rsplit(" - ", 1)
                else:
                    names_part, role_part = entry, "Member"
                records.append(
                    {
                        "name": names_part.strip(),
                        "role": role_part.strip(),
                        "committee": f"Board of Studies ({current_subsection})",
                        "department": current_subsection,
                        "email": "",
                        "details": entry,
                    }
                )

        if current_person:
            records.append(current_person)

    # Also parse top-level leadership emails from about_us.txt
    about_path = data_dir / "about_us.txt"
    if about_path.exists():
        about_text = about_path.read_text(encoding="utf-8")
        email_blocks = re.findall(
            r"(Chairman|Name):\s*(.+?)\n(?:.*\n){0,3}?Email:\s*([^\s]+@cvr\.ac\.in)",
            about_text,
        )
        for label, name_val, email_val in email_blocks:
            records.append(
                {
                    "name": name_val.split(",")[0].strip(),
                    "role": "Leadership",
                    "committee": "Institute Leadership",
                    "department": "",
                    "email": email_val.strip(),
                    "details": name_val.strip(),
                }
            )

        # BUG-24 / BUG-06 fix: parse structured Principal / Director / Dean blocks
        # Format in about_us.txt:
        #   Principal:
        #   Name: Dr. K. Ramamohan Reddy, ...
        #   Email: principal@cvr.ac.in
        #   Role: Principal, CVRCE
        leadership_block_re = re.compile(
            r"^(Principal|Director|Vice Principal|Dean[^:]*?):\s*\n"
            r"(?:Source:[^\n]*\n)?"
            r"Name:\s*(.+?)\n"
            r"(?:Email:\s*([^\n]+)\n)?"
            r"(?:Role:\s*([^\n]+)\n)?",
            re.MULTILINE,
        )
        for m in leadership_block_re.finditer(about_text):
            title = m.group(1).strip()
            name_raw = m.group(2).strip()
            email_raw = (m.group(3) or "").strip()
            role_raw = (m.group(4) or title).strip()
            # Avoid duplicating entries already captured by email_blocks above
            name_clean = name_raw.split(",")[0].strip()
            if not any(r["name"] == name_clean and r["email"] == email_raw for r in records):
                records.append(
                    {
                        "name": name_clean,
                        "role": role_raw,
                        "committee": "Institute Leadership",
                        "department": "",
                        "email": email_raw,
                        "details": name_raw,
                    }
                )

    return records
