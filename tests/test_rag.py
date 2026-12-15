import os
import pytest
from app.rag import RAGStore
from app.llm import SynthesisEngine
from app.graph import ShopFloorCopilotGraph


@pytest.fixture(scope="module")
def setup_copilot():
    store = RAGStore("data", persist_dir="chroma_db")
    store.load_and_index()
    engine = SynthesisEngine()
    graph = ShopFloorCopilotGraph(store, engine)
    return store, engine, graph


def test_documents_and_chroma_indexed(setup_copilot):
    store, _, _ = setup_copilot
    assert len(store.documents) == 4
    assert "QC-SOP-014_Rev04_Incoming_Material_Inspection.pdf" in store.documents
    assert store.documents["QC-SOP-014_Rev04_Incoming_Material_Inspection.pdf"].is_active is True
    assert store.documents["QC-SOP-014_Rev03_Incoming_Material_Inspection.pdf"].is_active is False
    assert os.path.exists("chroma_db/manifest.json")
    assert store.vectorstore is not None
    assert store.vectorstore._collection.count() == len(store.chunks)


def test_sample_q1_coolant(setup_copilot):
    _, _, graph = setup_copilot
    q = "What is the recommended coolant concentration for the TX-200 CNC turning centre?"
    out = graph.invoke(q, thread_id="rag-q1")
    assert out["found"] is True
    assert "6 - 8 %" in out["answer"]
    assert out["citations"][0]["doc_id"] == "MNT-MAN-CNC-02"
    assert "verify_grounding" in out["graph_path"]


def test_sample_q2_al104(setup_copilot):
    _, _, graph = setup_copilot
    q = "The machine is showing alarm AL-104. What does it mean and what should the operator do?"
    out = graph.invoke(q, thread_id="rag-q2")
    assert out["found"] is True
    assert "lube" in out["answer"].lower()
    assert "ISO VG 68" in out["answer"]
    assert "RESET" in out["answer"]


def test_sample_q3_lockout(setup_copilot):
    _, _, graph = setup_copilot
    q = "Who is allowed to remove a lockout lock from a machine?"
    out = graph.invoke(q, thread_id="rag-q3")
    assert out["found"] is True
    plain = out["answer"].lower().replace("*", "")
    assert "own lock" in plain
    assert out["citations"][0]["doc_id"] == "SAF-SOP-003"


def test_sample_q4_bh220(setup_copilot):
    _, _, graph = setup_copilot
    q = "What is the outer diameter tolerance for the BH-220 bearing housing?"
    out = graph.invoke(q, thread_id="rag-q4")
    assert out["found"] is True
    assert "0.050" in out["answer"]
    assert out["citations"][0]["doc_id"] == "QC-SOP-014"
    assert out["citations"][0]["revision"] == "Rev 04"


def test_sample_q5_spindle_runout(setup_copilot):
    _, _, graph = setup_copilot
    q = "How often should spindle runout be checked, and who does it?"
    out = graph.invoke(q, thread_id="rag-q5")
    assert out["found"] is True
    assert "monthly" in out["answer"].lower()
    assert "maintenance technician" in out["answer"].lower()


def test_custom_q_quarantine_cage(setup_copilot):
    _, _, graph = setup_copilot
    q = "Where should rejected incoming material be moved, and who keeps the key?"
    out = graph.invoke(q, thread_id="rag-c1")
    assert out["found"] is True
    assert "Quarantine Cage Q1" in out["answer"]
    assert "Shift QC Supervisor" in out["answer"]


def test_custom_q_chuck_torque(setup_copilot):
    _, _, graph = setup_copilot
    q = "What torque and tightening pattern should be used when re-mounting the chuck on the TX-200 CNC?"
    out = graph.invoke(q, thread_id="rag-c2")
    assert out["found"] is True
    assert "110 Nm" in out["answer"]
    assert "criss-cross" in out["answer"].lower()


def test_custom_q_sampling_lot(setup_copilot):
    _, _, graph = setup_copilot
    q = "If a lot of 200 bought-out components arrives at receiving, how many samples must be inspected, and when is the lot rejected?"
    out = graph.invoke(q, thread_id="rag-c3")
    assert out["found"] is True
    assert "13" in out["answer"]
    assert out["citations"][0]["doc_id"] == "QC-SOP-014"


def test_custom_q_absent_lock_owner(setup_copilot):
    _, _, graph = setup_copilot
    q = "What steps must be followed if an operator leaves the plant with their lockout lock still attached?"
    out = graph.invoke(q, thread_id="rag-c4")
    assert out["found"] is True
    assert "Production Manager" in out["answer"]
    assert "Safety Officer" in out["answer"]
    assert "SF-12" in out["answer"]


def test_unanswerable_question_guardrail(setup_copilot):
    _, _, graph = setup_copilot
    q = "What is the recommended feed rate and spindle speed for cutting aluminium on the TX-200?"
    out = graph.invoke(q, thread_id="rag-oos")
    assert out["found"] is False
    assert "Not found in documents" in out["answer"]
    assert "refuse_out_of_scope" in out["graph_path"]


def test_multiturn_thread_memory(setup_copilot):
    _, _, graph = setup_copilot
    tid = "rag-multiturn"
    first = graph.invoke("Where should rejected incoming material be moved?", thread_id=tid)
    assert first["found"] is True
    assert "Quarantine Cage Q1" in first["answer"]

    second = graph.invoke("who holds the key for that?", thread_id=tid)
    assert second["found"] is True
    assert "Shift QC Supervisor" in second["answer"]


def test_multiturn_chained_range_followup(setup_copilot):
    _, _, graph = setup_copilot
    tid = "rag-multiturn-coolant"
    t1 = graph.invoke("coolant concentration ?", thread_id=tid)
    assert t1["found"] is True
    assert "6 - 8 %" in t1["answer"]
    assert all(c["doc_id"] == "MNT-MAN-CNC-02" for c in t1["citations"])

    t2 = graph.invoke("what it is?", thread_id=tid)
    assert t2["found"] is True
    assert "6 - 8 %" in t2["answer"]

    t3 = graph.invoke("im asking what is its highest percentage it can go?", thread_id=tid)
    assert t3["found"] is True
    assert "8 %" in t3["answer"]


def test_superseded_revision_explicit_query(setup_copilot):
    _, _, graph = setup_copilot
    out = graph.invoke("In QC-SOP-014 Rev 03, where was rejected material kept?", thread_id="rag-rev03")
    assert out["found"] is True
    assert "Gate 2" in out["answer"]
    assert out["revision_alert"] is not None
    assert out["revision_alert"]["type"] == "warning"
