from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_returns_503_before_model_load():
    # Without lifespan startup, pipe is None so /health should return 503
    resp = client.get("/health")
    assert resp.status_code == 503
