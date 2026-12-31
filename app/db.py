"""
Database persistence module for Cognitive-Utility-Aware Adaptive XAI.
Uses SQLite for robust, zero-configuration local persistence of interactions,
candidate evaluations, selector requests, user feedback, and personalized preferences.
"""

import sqlite3
import json
import os
from typing import Dict, List, Optional, Any
from datetime import datetime
from app.config import CANDIDATE_SPECS, INITIAL_PREFERENCE

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(os.path.dirname(DB_DIR), "data", "xai_persistence.db")

def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes tables and indexes."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # 1. User preferences table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_preferences (
            user_id TEXT NOT NULL,
            candidate_type TEXT NOT NULL,
            preference_score REAL NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, candidate_type)
        )
        """)
        
        # 2. Predictions log table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            input_json TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            prob_good REAL NOT NULL,
            prob_bad REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # 3. Selector requests table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS selector_requests (
            id TEXT PRIMARY KEY,
            prediction_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            mode TEXT NOT NULL,
            intent TEXT NOT NULL,
            selected_candidate TEXT,
            selected_score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id)
        )
        """)
        
        # 4. Candidate evaluations table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidate_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            candidate_type TEXT NOT NULL,
            utility REAL NOT NULL,
            fidelity REAL NOT NULL,
            preference REAL NOT NULL,
            cognitive_cost REAL NOT NULL,
            complexity REAL NOT NULL,
            raw_score REAL NOT NULL,
            norm_score REAL NOT NULL,
            rank_order INTEGER NOT NULL,
            is_eligible INTEGER NOT NULL,
            selection_reason TEXT,
            FOREIGN KEY (request_id) REFERENCES selector_requests(id)
        )
        """)
        
        # 5. Feedback records table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            candidate_type TEXT NOT NULL,
            action TEXT NOT NULL,
            prior_preference REAL NOT NULL,
            updated_preference REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (request_id) REFERENCES selector_requests(id)
        )
        """)
        
        conn.commit()

# Database Access Helpers

def get_user_preferences(user_id: str = "default_user") -> Dict[str, float]:
    """Retrieves current preference scores for a user. Initializes defaults if missing."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT candidate_type, preference_score FROM user_preferences WHERE user_id = ?", (user_id,))
        rows = cursor.fetchall()
        prefs = {r["candidate_type"]: float(r["preference_score"]) for r in rows}
        
        # Fill missing candidates with INITIAL_PREFERENCE
        missing = False
        for c in CANDIDATE_SPECS.keys():
            if c not in prefs:
                prefs[c] = INITIAL_PREFERENCE
                cursor.execute(
                    "INSERT OR REPLACE INTO user_preferences (user_id, candidate_type, preference_score) VALUES (?, ?, ?)",
                    (user_id, c, INITIAL_PREFERENCE)
                )
                missing = True
        if missing:
            conn.commit()
        return prefs

def update_user_preference(user_id: str, candidate_type: str, new_score: float) -> float:
    """Updates a single candidate preference score, clamped to [0.0, 1.0]."""
    clamped = max(0.0, min(1.0, float(new_score)))
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT OR REPLACE INTO user_preferences (user_id, candidate_type, preference_score, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        """, (user_id, candidate_type, clamped))
        conn.commit()
    return clamped

def reset_user_preferences(user_id: str = "default_user") -> Dict[str, float]:
    """Resets preferences back to neutral 0.50."""
    with get_connection() as conn:
        cursor = conn.cursor()
        for c in CANDIDATE_SPECS.keys():
            cursor.execute(
                "INSERT OR REPLACE INTO user_preferences (user_id, candidate_type, preference_score, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
                (user_id, c, INITIAL_PREFERENCE)
            )
        conn.commit()
    return {c: INITIAL_PREFERENCE for c in CANDIDATE_SPECS.keys()}

def record_prediction(pred_id: str, input_dict: dict, pred_class: str, prob_good: float, prob_bad: float):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO predictions (id, input_json, predicted_class, prob_good, prob_bad)
        VALUES (?, ?, ?, ?, ?)
        """, (pred_id, json.dumps(input_dict), pred_class, prob_good, prob_bad))
        conn.commit()

def record_selector_request(
    request_id: str,
    prediction_id: str,
    user_id: str,
    mode: str,
    intent: str,
    selected_candidate: Optional[str],
    selected_score: Optional[float],
    candidate_evals: List[Dict[str, Any]]
):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO selector_requests (id, prediction_id, user_id, mode, intent, selected_candidate, selected_score)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (request_id, prediction_id, user_id, mode, intent, selected_candidate, selected_score))
        
        for cand in candidate_evals:
            cursor.execute("""
            INSERT INTO candidate_evaluations (
                request_id, candidate_type, utility, fidelity, preference,
                cognitive_cost, complexity, raw_score, norm_score, rank_order, is_eligible, selection_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                request_id,
                cand["candidate_type"],
                cand.get("utility", 0.0),
                cand.get("fidelity", 0.0),
                cand.get("preference", 0.0),
                cand.get("cognitive_cost", 0.0),
                cand.get("complexity", 0.0),
                cand.get("raw_score", 0.0),
                cand.get("norm_score", 0.0),
                cand.get("rank_order", 0),
                1 if cand.get("is_eligible", True) else 0,
                cand.get("selection_reason", "")
            ))
        conn.commit()

def record_feedback(
    request_id: str,
    user_id: str,
    candidate_type: str,
    action: str,
    prior_pref: float,
    updated_pref: float
) -> int:
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO feedback_records (request_id, user_id, candidate_type, action, prior_preference, updated_preference)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (request_id, user_id, candidate_type, action, prior_pref, updated_pref))
        feedback_id = cursor.lastrowid
        conn.commit()
        return feedback_id

def get_feedback_history(user_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute("""
            SELECT id, request_id, user_id, candidate_type, action, prior_preference, updated_preference, created_at
            FROM feedback_records WHERE user_id = ? ORDER BY id DESC LIMIT ?
            """, (user_id, limit))
        else:
            cursor.execute("""
            SELECT id, request_id, user_id, candidate_type, action, prior_preference, updated_preference, created_at
            FROM feedback_records ORDER BY id DESC LIMIT ?
            """, (limit,))
        rows = cursor.fetchall()
        return [dict(r) for r in rows]

def get_dashboard_live_stats() -> Dict[str, Any]:
    """Aggregates real statistics from SQLite database."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Total predictions
        cursor.execute("SELECT COUNT(*) AS c FROM predictions")
        pred_count = cursor.fetchone()["c"]
        
        # Total candidate evaluations
        cursor.execute("SELECT COUNT(*) AS c FROM candidate_evaluations")
        cand_count = cursor.fetchone()["c"]
        
        # Total feedback ratings
        cursor.execute("SELECT COUNT(*) AS c FROM feedback_records")
        feedback_count = cursor.fetchone()["c"]
        
        # Feedback action breakdown
        cursor.execute("SELECT action, COUNT(*) AS c FROM feedback_records GROUP BY action")
        feedback_actions = {r["action"]: r["c"] for r in cursor.fetchall()}
        
        # Total requests
        cursor.execute("SELECT COUNT(*) AS c FROM selector_requests")
        req_count = cursor.fetchone()["c"]
        
        # Mode breakdown
        cursor.execute("SELECT mode, COUNT(*) AS c FROM selector_requests GROUP BY mode")
        modes = {r["mode"]: r["c"] for r in cursor.fetchall()}
        
        # Mean scores for ADAPTIVE and STATIC
        cursor.execute("SELECT AVG(selected_score) AS avg_s FROM selector_requests WHERE mode = 'ADAPTIVE' AND selected_score IS NOT NULL")
        adaptive_mean = cursor.fetchone()["avg_s"]
        
        cursor.execute("SELECT AVG(selected_score) AS avg_s FROM selector_requests WHERE mode = 'STATIC' AND selected_score IS NOT NULL")
        static_mean = cursor.fetchone()["avg_s"]
        
        # Candidate presentation count
        cursor.execute("""
        SELECT selected_candidate, COUNT(*) AS c FROM selector_requests 
        WHERE selected_candidate IS NOT NULL 
        GROUP BY selected_candidate
        """)
        presentation_counts = {r["selected_candidate"]: r["c"] for r in cursor.fetchall()}
        
        # Active users count
        cursor.execute("SELECT COUNT(DISTINCT user_id) AS c FROM selector_requests")
        active_users = cursor.fetchone()["c"]
        
        return {
            "predictions_evaluated": pred_count,
            "candidate_records": cand_count,
            "recorded_feedback_ratings": feedback_count,
            "feedback_breakdown": feedback_actions,
            "tracked_selector_requests": req_count,
            "adaptive_requests": modes.get("ADAPTIVE", 0),
            "static_requests": modes.get("STATIC", 0),
            "full_requests": modes.get("FULL", 0),
            "adaptive_mean_objective": round(float(adaptive_mean), 4) if adaptive_mean is not None else None,
            "static_mean_objective": round(float(static_mean), 4) if static_mean is not None else None,
            "full_mean_objective": "Not applicable",
            "active_users": active_users,
            "presentation_counts": presentation_counts
        }

# Initialize tables when module is imported
init_db()
