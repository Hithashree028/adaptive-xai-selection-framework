"""
FastAPI application backend for Cognitive-Utility-Aware Adaptive XAI.
Provides RESTful endpoints for prediction, multi-mode explanation selection,
feedback persistence, and live dashboard analytics.
"""

from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import os
from typing import Dict, Any, Optional

from app.config import (
    CANDIDATE_SPECS, INTENT_UTILITIES, WEIGHTS, SCORE_OFFSET,
    PAPER_REPORTED_RESULTS
)
from app.db import get_dashboard_live_stats, get_user_preferences
from app.ml_pipeline import pipeline_singleton
from app.selector import selector_singleton
from app.personalization import personalization_singleton

app = FastAPI(
    title="Cognitive-Utility-Aware Adaptive XAI",
    description="Adaptive XAI framework for personalized explanation selection on credit risk classification",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")

@app.on_event("startup")
def startup_event():
    """Initializes the ML pipeline on server start."""
    pipeline_singleton.initialize()

# ----------------- API Endpoints -----------------

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "pipeline_initialized": pipeline_singleton._is_initialized,
        "test_cases": len(pipeline_singleton.y_test) if pipeline_singleton.y_test is not None else 0
    }

@app.get("/api/overview")
def get_project_overview():
    return {
        "title": "Cognitive-Utility-Aware Adaptive XAI for Personalized Explanation Selection",
        "authors": [
            "Bhoomika G Juktimath", "Hithashree H H", "Jothi Sree V", "Bhuvana Mohini", "Souvik Ghosh"
        ],
        "institution": "Dept. of CSE (AI & ML), Dayananda Sagar University, Bengaluru, India",
        "dataset_name": "Statlog German Credit Data (UCI / OpenML data_id=31)",
        "classifier": "Random Forest Classifier (Stratified 80:20 Train/Test Split, Seed 42)",
        "abstract": (
            "Explainable AI offers diverse interpretation methods, but finding the most suitable explanation "
            "for specific tasks and users remains challenging. We present a Cognitive-Utility-Aware Adaptive XAI Framework "
            "combining six explanation methods (Simple Summary, Feature Importance, SHAP, LIME, Counterfactual, and Technical Explanation) "
            "with a multi-objective selection function and a persistent feedback loop across three research modes (FULL, STATIC, ADAPTIVE)."
        ),
        "scoring_equation": "S(e, u) = 0.35*U(e,u) + 0.25*F(e) + 0.20*P(e,u) - 0.15*C(e) - 0.05*K(e)",
        "normalization_equation": "Snorm = clamp(S + 0.20, 0, 1)",
        "modes": {
            "FULL": "Presents all eligible explanation candidates together without single-candidate selection score.",
            "STATIC": "Applies fixed Feature Importance policy regardless of conversational intent or preferences.",
            "ADAPTIVE": "Ranks eligible candidates via multi-objective utility, fidelity, preference, cost, and complexity."
        },
        "candidate_specs": CANDIDATE_SPECS,
        "intent_utilities": INTENT_UTILITIES,
        "weights": WEIGHTS
    }

@app.get("/api/model/metrics")
def get_model_metrics():
    """Returns holdout metrics and comparison with submitted chapter reported metrics."""
    pipeline_singleton.initialize()
    live_metrics = pipeline_singleton.holdout_metrics
    paper_metrics = PAPER_REPORTED_RESULTS["metrics"]
    paper_cm = PAPER_REPORTED_RESULTS["confusion_matrix"]
    
    return {
        "live_metrics": live_metrics,
        "paper_reported_metrics": paper_metrics,
        "paper_reported_confusion_matrix": paper_cm,
        "comparison": {
            "accuracy_diff": round(live_metrics["accuracy"] - paper_metrics["accuracy"], 2),
            "precision_good_diff": round(live_metrics["precision_good"] - paper_metrics["precision_good"], 2),
            "recall_good_diff": round(live_metrics["recall_good"] - paper_metrics["recall_good"], 2),
            "f1_good_diff": round(live_metrics["f1_good"] - paper_metrics["f1_good"], 2),
            "roc_auc_diff": round(live_metrics["roc_auc"] - paper_metrics["roc_auc"], 3)
        },
        "notes": "Live metrics are computed strictly from predictions on the held-out 200 instances using Random Forest."
    }

@app.get("/api/model/features")
def get_global_features():
    pipeline_singleton.initialize()
    return {
        "global_importance": pipeline_singleton.global_importance,
        "paper_top_features": PAPER_REPORTED_RESULTS["top_features"]
    }

@app.get("/api/presets")
def get_applicant_presets():
    pipeline_singleton.initialize()
    return pipeline_singleton.get_sample_presets()

@app.post("/api/predict")
def predict_applicant(payload: Dict[str, Any] = Body(...)):
    applicant_data = payload.get("applicant_data", payload)
    pred_res = pipeline_singleton.predict_instance(applicant_data)
    return pred_res

@app.post("/api/explain")
def request_explanation(payload: Dict[str, Any] = Body(...)):
    applicant_data = payload.get("applicant_data", {})
    mode = payload.get("mode", "ADAPTIVE")
    intent = payload.get("intent", "why_prediction")
    user_id = payload.get("user_id", "default_user")
    
    if not applicant_data:
        # Fallback to default paper applicant
        applicant_data = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
        
    result = selector_singleton.execute_request(
        input_data=applicant_data,
        mode=mode,
        intent=intent,
        user_id=user_id
    )
    return result

@app.post("/api/feedback")
def submit_feedback(payload: Dict[str, Any] = Body(...)):
    request_id = payload.get("request_id")
    candidate_type = payload.get("candidate_type")
    action = payload.get("action")
    user_id = payload.get("user_id", "default_user")
    
    if not all([request_id, candidate_type, action]):
        raise HTTPException(status_code=400, detail="Missing required fields: request_id, candidate_type, action")
        
    try:
        feedback_res = personalization_singleton.process_feedback(
            request_id=request_id,
            user_id=user_id,
            candidate_type=candidate_type,
            action=action
        )
        return feedback_res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/preferences")
def get_preferences(user_id: str = "default_user"):
    prefs = get_user_preferences(user_id)
    return {"user_id": user_id, "preferences": prefs, "specs": CANDIDATE_SPECS}

@app.post("/api/preferences/reset")
def reset_preferences(payload: Dict[str, Any] = Body(default={})):
    user_id = payload.get("user_id", "default_user")
    prefs = personalization_singleton.reset_preferences(user_id)
    return {"status": "success", "message": "Preferences reset to neutral 0.50", "preferences": prefs}

@app.get("/api/feedback/history")
def get_feedback_log(user_id: Optional[str] = None, limit: int = 50):
    history = personalization_singleton.get_history(user_id=user_id, limit=limit)
    return {"count": len(history), "history": history}

@app.get("/api/dashboard")
def get_dashboard_data():
    live_stats = get_dashboard_live_stats()
    return {
        "submitted_paper_reported": PAPER_REPORTED_RESULTS["selector_activity"],
        "current_implementation_live": live_stats,
        "methodology_disclaimer": (
            "Historical paper metrics report uncontrolled aggregate observations. "
            "Live results reflect actual recorded transactions in SQLite persistence. "
            "Neither computational metric constitutes empirical proof of reduced human cognitive load or improved lending decisions."
        )
    }

# ----------------- Static UI Hosting -----------------

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse({"message": "Cognitive-Utility-Aware Adaptive XAI Backend API running. Static UI not yet deployed."})
