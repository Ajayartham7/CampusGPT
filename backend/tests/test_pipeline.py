"""Unit and integration tests for Modules 1-4 (no external LLM calls required)."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.config import DATA_DIR, EMBEDDING_MODEL_NAME
from backend.ingestion.chunker import load_and_chunk_documents
from backend.ingestion.vector_store import VectorStoreManager
from backend.rag.router import QueryRouter
from backend.structured.store import StructuredStore
from backend.api import app


def test_chunking_preserves_metadata():
    chunks = load_and_chunk_documents(DATA_DIR)
    assert len(chunks) > 50, "Expected more than 50 chunks from the data directory"
    doc_types = {c.metadata["doc_type"] for c in chunks}
    assert {"about", "academics", "transport", "placements", "governance"}.issubset(doc_types)
    for c in chunks:
        assert c.text.startswith("[Source: ")
        assert "source_file" in c.metadata
        assert "department" in c.metadata


def test_structured_store_builds_and_queries(tmp_path: Path):
    db_path = tmp_path / "test_campus.db"
    store = StructuredStore(db_path=db_path)
    counts = store.build_db(DATA_DIR)

    # BUG-17 fix: use >= for counts that may grow as data files are updated,
    # and add comments explaining what each number represents.
    # 54 exclusive college bus routes as of Dec 2026 data extract
    assert counts["bus_routes"] >= 54, f"Expected at least 54 bus routes, got {counts['bus_routes']}"
    assert counts["bus_stops"] > 200, f"Expected >200 bus stops, got {counts['bus_stops']}"
    # 12 B.Tech + 6 M.Tech = 18 programmes as of AY 2026-27
    assert counts["courses"] >= 18, f"Expected at least 18 courses, got {counts['courses']}"
    assert counts["placement_offers"] > 100
    assert counts["faculty_governance"] > 100

    # Exact route lookup — Route 14 driver is Sridhar Reddy per bus_routes.txt
    r14 = store.find_bus_by_route(14)
    assert r14 is not None
    assert "Sridhar Reddy" in r14["driver_name"]

    # Stop lookup — Route 35 covers Kukatpally per bus_routes.txt
    kukatpally = store.find_buses_by_stop("Kukatpally")
    assert any(r["route_number"] == 35 for r in kukatpally)

    # Course intake — 12 B.Tech programmes totalling 2,040 seats as of AY 2026-27
    btech = store.query_courses("B.Tech")
    total_seats = sum(c["intake_seats"] for c in btech)
    assert total_seats >= 2040, f"Expected at least 2040 B.Tech seats, got {total_seats}"

    # Placement query — Google offer in 2025-26 at Rs. 55,00,000
    p26 = store.query_placements(academic_year="2025-26", company="Google")
    assert len(p26["offers"]) >= 1
    assert p26["offers"][0]["salary_inr"] == 5500000

    # Faculty query
    ramesh = store.query_faculty(name_query="C. Ramesh")
    assert len(ramesh) >= 1

    # BUG-03 fix validation: latest placement year should be returned
    latest_year = store.get_latest_placement_year()
    assert latest_year is not None
    assert "-" in latest_year  # format "YYYY-YY"

    # BUG-06 / BUG-24 fix validation: Principal should now be findable by role
    principal_rows = store.query_faculty(role_or_committee_query="principal")
    assert len(principal_rows) >= 1, (
        "Principal not found in faculty_governance table. "
        "Check parser.py BUG-06 fix and about_us.txt BUG-24 fix."
    )


def test_router_intents(tmp_path: Path):
    db_path = tmp_path / "test_router.db"
    store = StructuredStore(db_path=db_path)
    store.build_db(DATA_DIR)
    router = QueryRouter(structured_store=store)

    assert router.route("Which bus goes to Kukatpally?").intent == "bus"
    assert router.route("What was the highest placement package in 2026?").intent == "placements"
    assert router.route("How many B.Tech seats are offered at CVR?").intent == "courses"
    assert router.route("Who is the HoD of CSE?").intent == "faculty"
    assert router.route("Tell me about the library and hostel facilities").intent == "general"

    # BUG-01 fix validation: "principal" query should route to faculty
    assert router.route("Who is CVR Principal?").intent == "faculty"
    # BUG-02 fix validation: "director" and "vice principal" should route to faculty
    assert router.route("Who is the Director of CVR?").intent == "faculty"
    assert router.route("Who is the Vice Principal?").intent == "faculty"
    # BUG-05 fix validation: "Dr." prefix should route to faculty
    assert router.route("Who is Dr. Ramesh?").intent == "faculty"


def test_api_health_endpoint():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["embedding_model"] == EMBEDDING_MODEL_NAME
    # BUG-18 fix: also verify index readiness so a fresh clone without built
    # indexes doesn't silently pass while /chat would fail
    assert data["sqlite_ready"] is True, "SQLite DB not found — run /reindex first"
    assert data["vector_index"] is not None, "Vector index not found — run /reindex first"


def test_cse_hod_lookup(tmp_path: Path):
    db_path = tmp_path / "test_hod.db"
    store = StructuredStore(db_path=db_path)
    store.build_db(DATA_DIR)

    cse_hods = store.query_faculty(department_query="CSE", role_or_committee_query="Head")
    assert any("Vani Vathsala" in r["name"] for r in cse_hods)


def test_conversational_memory_contextualizes_followup(tmp_path: Path):
    from unittest.mock import MagicMock
    from backend.rag.chain import CampusRAGChain

    db_path = tmp_path / "test_conv.db"
    store = StructuredStore(db_path=db_path)
    store.build_db(DATA_DIR)
    router = QueryRouter(structured_store=store)

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    chain = CampusRAGChain(router=router, retriever=mock_retriever, groq_api_key="test-key")

    # Mock Groq client responses for Turn 1, Turn 2 rewrite, and Turn 2 answer
    def make_resp(text: str):
        msg = MagicMock()
        msg.content = text
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    chain.client = MagicMock()
    chain.client.chat.completions.create.side_effect = [
        make_resp("CSE has 720 seats at CVR College of Engineering."),
        make_resp("Who is the HOD of the CSE department at CVR College of Engineering?"),
        make_resp("The HOD of CSE is Dr. A. Vani Vathsala."),
    ]

    r1 = chain.answer(
        "What are the total number of seats available for CSE department in CVR College of Engineering?",
        session_id="conv-1",
    )
    assert r1["debug"]["intent"] == "courses"

    r2 = chain.answer("direct HOD", session_id="conv-1")
    assert r2["debug"]["intent"] == "faculty"
    assert "CSE" in r2["debug"]["rewritten_query"]
    assert "Dr. A. Vani Vathsala" in r2["answer"]
