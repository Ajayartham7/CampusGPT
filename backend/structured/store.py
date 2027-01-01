"""SQLite structured store and deterministic query helpers."""

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DATA_DIR, SQLITE_DB_PATH, STORAGE_DIR
from backend.structured.parser import (
    parse_bus_routes,
    parse_courses,
    parse_faculty_governance,
    parse_placements,
)
from backend.timetable.store import TimetableStore


class StructuredStore:
    """Manages SQLite tables for deterministic lookups (buses, placements, faculty, courses)."""

    def __init__(self, db_path: Path = SQLITE_DB_PATH) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def build_db(self, data_dir: Path = DATA_DIR) -> Dict[str, int]:
        """Rebuild all structured tables cleanly from rag_data_clean."""
        routes, stops = parse_bus_routes(data_dir)
        summaries, offers = parse_placements(data_dir)
        courses = parse_courses(data_dir)
        faculty = parse_faculty_governance(data_dir)

        with self._connect() as conn:
            cur = conn.cursor()
            cur.executescript(
                """
                DROP TABLE IF EXISTS bus_stops;
                DROP TABLE IF EXISTS bus_routes;
                DROP TABLE IF EXISTS placement_summaries;
                DROP TABLE IF EXISTS placement_offers;
                DROP TABLE IF EXISTS courses;
                DROP TABLE IF EXISTS faculty_governance;

                CREATE TABLE bus_routes (
                    route_number INTEGER PRIMARY KEY,
                    driver_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    start_time TEXT,
                    stops_raw TEXT NOT NULL
                );

                CREATE TABLE bus_stops (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    route_number INTEGER NOT NULL,
                    stop_order INTEGER NOT NULL,
                    stop_name TEXT NOT NULL,
                    FOREIGN KEY (route_number) REFERENCES bus_routes(route_number)
                );

                CREATE TABLE placement_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    academic_year TEXT NOT NULL,
                    summary_text TEXT NOT NULL
                );

                CREATE TABLE placement_offers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    academic_year TEXT NOT NULL,
                    company TEXT NOT NULL,
                    selected_count INTEGER,
                    salary_inr INTEGER,
                    salary_raw TEXT NOT NULL,
                    internship TEXT
                );

                CREATE TABLE courses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    degree_level TEXT NOT NULL,
                    programme TEXT NOT NULL,
                    intake_seats INTEGER NOT NULL
                );

                CREATE TABLE faculty_governance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    committee TEXT NOT NULL,
                    department TEXT,
                    email TEXT,
                    details TEXT
                );
                """
            )

            cur.executemany(
                "INSERT INTO bus_routes (route_number, driver_name, phone, start_time, stops_raw) VALUES (:route_number, :driver_name, :phone, :start_time, :stops_raw)",
                routes,
            )
            cur.executemany(
                "INSERT INTO bus_stops (route_number, stop_order, stop_name) VALUES (:route_number, :stop_order, :stop_name)",
                stops,
            )
            cur.executemany(
                "INSERT INTO placement_summaries (academic_year, summary_text) VALUES (:academic_year, :summary_text)",
                summaries,
            )
            cur.executemany(
                "INSERT INTO placement_offers (academic_year, company, selected_count, salary_inr, salary_raw, internship) VALUES (:academic_year, :company, :selected_count, :salary_inr, :salary_raw, :internship)",
                offers,
            )
            cur.executemany(
                "INSERT INTO courses (degree_level, programme, intake_seats) VALUES (:degree_level, :programme, :intake_seats)",
                courses,
            )
            cur.executemany(
                "INSERT INTO faculty_governance (name, role, committee, department, email, details) VALUES (:name, :role, :committee, :department, :email, :details)",
                faculty,
            )
            conn.commit()

        return {
            "bus_routes": len(routes),
            "bus_stops": len(stops),
            "placement_summaries": len(summaries),
            "placement_offers": len(offers),
            "courses": len(courses),
            "faculty_governance": len(faculty),
        }

    # Wire in timetable build so /reindex builds everything at once
    def build_all(self, data_dir: Path = DATA_DIR) -> Dict[str, int]:
        """Build all structured tables (existing + timetable)."""
        counts = self.build_db(data_dir)
        tt_store = TimetableStore(db_path=self.db_path)
        tt_counts = tt_store.build_timetable_db(data_dir)
        counts.update(tt_counts)
        return counts

    # --- Deterministic Query Methods ---

    def get_latest_placement_year(self) -> Optional[str]:
        """Return the most recent academic_year present in placement_summaries."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT academic_year FROM placement_summaries ORDER BY academic_year DESC LIMIT 1"
            ).fetchone()
            return dict(row)["academic_year"] if row else None

    def find_bus_by_route(self, route_number: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bus_routes WHERE route_number = ?", (route_number,)
            ).fetchone()
            return dict(row) if row else None

    def find_buses_by_stop(self, stop_query: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT br.route_number, br.driver_name, br.phone, br.start_time, br.stops_raw
                FROM bus_routes br
                LEFT JOIN bus_stops bs ON br.route_number = bs.route_number
                WHERE LOWER(bs.stop_name) LIKE LOWER(?) OR LOWER(br.stops_raw) LIKE LOWER(?)
                ORDER BY br.route_number
                """,
                (f"%{stop_query}%", f"%{stop_query}%"),
            ).fetchall()
            return [dict(r) for r in rows]

    def query_placements(
        self,
        academic_year: Optional[str] = None,
        company: Optional[str] = None,
        min_salary_inr: Optional[int] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            sum_sql = "SELECT academic_year, summary_text FROM placement_summaries WHERE 1=1"
            sum_params: List[Any] = []
            if academic_year:
                sum_sql += " AND academic_year LIKE ?"
                sum_params.append(f"%{academic_year}%")
            summaries = [dict(r) for r in conn.execute(sum_sql, sum_params).fetchall()]

            off_sql = "SELECT academic_year, company, selected_count, salary_inr, salary_raw, internship FROM placement_offers WHERE 1=1"
            off_params: List[Any] = []
            if academic_year:
                off_sql += " AND academic_year LIKE ?"
                off_params.append(f"%{academic_year}%")
            if company:
                off_sql += " AND LOWER(company) LIKE LOWER(?)"
                off_params.append(f"%{company}%")
            if min_salary_inr is not None:
                off_sql += " AND salary_inr >= ?"
                off_params.append(min_salary_inr)
            off_sql += " ORDER BY academic_year DESC, COALESCE(salary_inr, 0) DESC LIMIT ?"
            off_params.append(limit)
            offers = [dict(r) for r in conn.execute(off_sql, off_params).fetchall()]

            return {"summaries": summaries, "offers": offers}

    def query_courses(self, degree_level: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if degree_level:
                rows = conn.execute(
                    "SELECT degree_level, programme, intake_seats FROM courses WHERE LOWER(degree_level) = LOWER(?)",
                    (degree_level,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT degree_level, programme, intake_seats FROM courses"
                ).fetchall()
            return [dict(r) for r in rows]

    def query_faculty(
        self,
        name_query: Optional[str] = None,
        department_query: Optional[str] = None,
        role_or_committee_query: Optional[str] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT name, role, committee, department, email, details FROM faculty_governance WHERE 1=1"
            params: List[Any] = []
            if name_query:
                sql += " AND (LOWER(name) LIKE LOWER(?) OR LOWER(details) LIKE LOWER(?))"
                params.extend([f"%{name_query}%", f"%{name_query}%"])
            if department_query:
                sql += " AND (LOWER(department) LIKE LOWER(?) OR LOWER(committee) LIKE LOWER(?) OR LOWER(details) LIKE LOWER(?))"
                params.extend([f"%{department_query}%", f"%{department_query}%", f"%{department_query}%"])
            if role_or_committee_query:
                if role_or_committee_query.lower() == "head":
                    sql += " AND (LOWER(role) LIKE '%head%' OR LOWER(committee) LIKE '%head%' OR LOWER(details) LIKE '%head%' OR LOWER(details) LIKE '%hod%')"
                else:
                    sql += " AND (LOWER(role) LIKE LOWER(?) OR LOWER(committee) LIKE LOWER(?) OR LOWER(details) LIKE LOWER(?))"
                    params.extend([
                        f"%{role_or_committee_query}%",
                        f"%{role_or_committee_query}%",
                        f"%{role_or_committee_query}%",
                    ])
            sql += " LIMIT ?"
            params.append(limit)
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
