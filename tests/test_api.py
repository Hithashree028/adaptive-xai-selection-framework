"""
Tests for FastAPI REST Endpoints and Dashboard Integrity.
"""

import pytest
import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"

def test_api_overview(client):
    res = client.get("/api/overview")
    assert res.status_code == 200
    data = res.json()
    assert "Cognitive-Utility-Aware" in data["title"]
    assert "modes" in data
    assert "scoring_equation" in data

def test_api_model_metrics(client):
    res = client.get("/api/model/metrics")
    assert res.status_code == 200
    data = res.json()
    assert "live_metrics" in data
    assert "paper_reported_metrics" in data
    assert data["paper_reported_metrics"]["accuracy"] == 73.0

def test_api_predict(client):
    res_presets = client.get("/api/presets")
    presets = res_presets.json()
    paper_case = presets["paper_case"]["data"]
    
    res = client.post("/api/predict", json={"applicant_data": paper_case})
    assert res.status_code == 200
    data = res.json()
    assert "predicted_class" in data
    assert data["predicted_class"] == "Bad Credit Risk"

def test_api_explain(client):
    res_presets = client.get("/api/presets")
    presets = res_presets.json()
    paper_case = presets["paper_case"]["data"]
    
    payload = {
        "applicant_data": paper_case,
        "mode": "ADAPTIVE",
        "intent": "why_prediction",
        "user_id": "api_test_user"
    }
    res = client.post("/api/explain", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "ADAPTIVE"
    assert data["selected_candidate"] is not None
    assert len(data["candidate_evaluations"]) == 6

def test_api_feedback_and_dashboard(client):
    # Execute an explanation first
    res_presets = client.get("/api/presets")
    presets = res_presets.json()
    paper_case = presets["paper_case"]["data"]
    
    exp_res = client.post("/api/explain", json={
        "applicant_data": paper_case,
        "mode": "ADAPTIVE",
        "intent": "why_prediction",
        "user_id": "dashboard_user"
    }).json()
    req_id = exp_res["request_id"]
    
    # Submit feedback
    fb_res = client.post("/api/feedback", json={
        "request_id": req_id,
        "candidate_type": "simple_summary",
        "action": "Useful",
        "user_id": "dashboard_user"
    })
    assert fb_res.status_code == 200
    
    # Query dashboard
    dash_res = client.get("/api/dashboard")
    assert dash_res.status_code == 200
    dash_data = dash_res.json()
    assert "submitted_paper_reported" in dash_data
    assert "current_implementation_live" in dash_data
    assert dash_data["current_implementation_live"]["predictions_evaluated"] > 0
    assert dash_data["current_implementation_live"]["recorded_feedback_ratings"] > 0
