from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["orchestrator"] == "langgraph"
    assert data["vector_store"] == "chromadb"
    assert data["indexed_documents"] == 4
    assert data["vector_chunks"] > 0


def test_index_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Shop Floor Copilot" in response.text
    assert "Grounded SOP Assistant" in response.text
    assert "questionInput" in response.text


def test_documents_api():
    response = client.get("/api/documents")
    assert response.status_code == 200
    docs = response.json()["documents"]
    assert len(docs) == 4
    rev04 = next(d for d in docs if "Rev04" in d["filename"])
    rev03 = next(d for d in docs if "Rev03" in d["filename"])
    assert rev04["is_active"] is True
    assert rev03["is_active"] is False


def test_query_sample_q1():
    response = client.post(
        "/api/query",
        json={
            "question": "What is the recommended coolant concentration for the TX-200 CNC turning centre?",
            "thread_id": "api-test-q1",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert "6 - 8 %" in data["answer"]
    assert len(data["citations"]) > 0
    assert "normalize_and_route" in data["graph_path"]
    assert "verify_grounding" in data["graph_path"]


def test_query_alarm_al104():
    response = client.post(
        "/api/query",
        json={
            "question": "The machine is showing alarm AL-104. What does it mean and what should the operator do?",
            "thread_id": "api-test-q2",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert "lube" in data["answer"].lower()
    assert "ISO VG 68" in data["answer"]


def test_query_out_of_scope():
    response = client.post(
        "/api/query",
        json={
            "question": "What is the recommended feed rate and spindle speed for cutting aluminium on the TX-200?",
            "thread_id": "api-test-oos",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert "Not found in documents" in data["answer"]
    assert "refuse_out_of_scope" in data["graph_path"]


def test_query_empty():
    response = client.post("/api/query", json={"question": ""})
    assert response.status_code == 400
