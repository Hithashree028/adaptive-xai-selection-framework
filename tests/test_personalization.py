"""
Tests for Feedback-Based Personalization:
1. Useful (+alpha)
2. Not Useful (-alpha)
3. Skip (neutral)
4. Explain Differently (-damping)
5. Persistent storage in SQLite
6. Influence on future ADAPTIVE ranking
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.personalization import personalization_singleton
from app.selector import selector_singleton
from app.ml_pipeline import pipeline_singleton
from app.db import get_user_preferences

def test_feedback_actions():
    test_user = "test_user_personalization"
    personalization_singleton.reset_preferences(test_user)
    
    # 1. Useful action
    fb1 = personalization_singleton.process_feedback(
        request_id="req_test_1",
        user_id=test_user,
        candidate_type="shap",
        action="Useful"
    )
    assert fb1["action"] == "Useful"
    assert fb1["updated_preference"] > fb1["prior_preference"]
    
    # 2. Skip action (neutral)
    prior_cf = fb1["current_preferences"]["counterfactual"]
    fb2 = personalization_singleton.process_feedback(
        request_id="req_test_2",
        user_id=test_user,
        candidate_type="counterfactual",
        action="Skip"
    )
    assert fb2["action"] == "Skip"
    assert fb2["updated_preference"] == prior_cf
    
    # 3. Not Useful action
    fb3 = personalization_singleton.process_feedback(
        request_id="req_test_3",
        user_id=test_user,
        candidate_type="simple_summary",
        action="Not Useful"
    )
    assert fb3["action"] == "Not Useful"
    assert fb3["updated_preference"] < fb3["prior_preference"]
    
    # 4. Explain Differently action
    fb4 = personalization_singleton.process_feedback(
        request_id="req_test_4",
        user_id=test_user,
        candidate_type="lime",
        action="Explain Differently"
    )
    assert fb4["action"] == "Explain Differently"
    assert fb4["updated_preference"] < fb4["prior_preference"]

def test_feedback_influences_future_ranking():
    """
    Demonstrates the complete end-to-end personalization cycle:
    1. Neutral user has a specific ranking under 'general_overview'.
    2. User submits negative feedback for the top candidate repeatedly.
    3. User submits positive feedback for an alternative candidate.
    4. Preferences update persistently.
    5. Next ADAPTIVE request uses updated preferences, changing the top candidate!
    """
    pipeline_singleton.initialize()
    case = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
    user = "ranking_shift_user"
    personalization_singleton.reset_preferences(user)
    
    # Initial request under general_overview
    res_initial = selector_singleton.execute_request(
        input_data=case, mode="ADAPTIVE", intent="general_overview", user_id=user
    )
    initial_selected = res_initial["selected_candidate"]
    
    # User repeatedly downvotes initial_selected and upvotes 'technical_explanation'
    for i in range(3):
        personalization_singleton.process_feedback(
            request_id=f"shift_down_{i}",
            user_id=user,
            candidate_type=initial_selected,
            action="Not Useful"
        )
        personalization_singleton.process_feedback(
            request_id=f"shift_up_{i}",
            user_id=user,
            candidate_type="technical_explanation",
            action="Useful"
        )
        
    prefs_after = get_user_preferences(user)
    assert prefs_after[initial_selected] < 0.30
    assert prefs_after["technical_explanation"] > 0.80
    
    # Subsequent ADAPTIVE request with updated preference profile
    res_subsequent = selector_singleton.execute_request(
        input_data=case, mode="ADAPTIVE", intent="general_overview", user_id=user
    )
    subsequent_selected = res_subsequent["selected_candidate"]
    
    # The selected candidate must have shifted due to the strong preference change!
    assert subsequent_selected != initial_selected

def test_demo_feedback_shifts():
    """
    Direct test for the requested 'Demonstrate Ranking Shift' workflow:
    - 3 negative feedback cycles on Simple Summary (-0.18 each)
    - 3 positive feedback cycles on SHAP (+0.18 each)
    - SQLite persistence of all 6 actions
    - Verifies preference profile updates accurately and influences candidate scores.
    """
    pipeline_singleton.initialize()
    case = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
    demo_user = "demo_faculty_user"
    personalization_singleton.reset_preferences(demo_user)
    
    # Check baseline preferences = 0.50
    initial_prefs = get_user_preferences(demo_user)
    assert initial_prefs["simple_summary"] == 0.50
    assert initial_prefs["shap"] == 0.50

    # Execute initial ADAPTIVE evaluation
    initial_res = selector_singleton.execute_request(
        input_data=case, mode="ADAPTIVE", intent="general_overview", user_id=demo_user
    )
    initial_evals = {c["candidate_type"]: c for c in initial_res["candidate_evaluations"]}
    
    # 3 negative feedback cycles on simple_summary (-0.18 each -> 0.50 - 3*0.18 = -0.04 -> clamped to 0.0)
    for i in range(3):
        fb = personalization_singleton.process_feedback(
            request_id=f"demo_req_neg_{i}",
            user_id=demo_user,
            candidate_type="simple_summary",
            action="Not Useful"
        )
        assert fb["action"] == "Not Useful"
        assert fb["delta"] == -0.18

    # 3 positive feedback cycles on shap (+0.18 each -> 0.50 + 3*0.18 = 1.04 -> clamped to 1.0)
    for i in range(3):
        fb = personalization_singleton.process_feedback(
            request_id=f"demo_req_pos_{i}",
            user_id=demo_user,
            candidate_type="shap",
            action="Useful"
        )
        assert fb["action"] == "Useful"
        assert fb["delta"] == 0.18

    # Verify updated preferences in SQLite
    updated_prefs = get_user_preferences(demo_user)
    assert updated_prefs["simple_summary"] == 0.0
    assert updated_prefs["shap"] == 1.0

    # Verify 6 feedback history records logged in SQLite
    history = personalization_singleton.get_history(user_id=demo_user, limit=10)
    assert len(history) >= 6

    # Execute subsequent ADAPTIVE request
    subsequent_res = selector_singleton.execute_request(
        input_data=case, mode="ADAPTIVE", intent="general_overview", user_id=demo_user
    )
    subsequent_evals = {c["candidate_type"]: c for c in subsequent_res["candidate_evaluations"]}

    # SHAP score must have increased due to +0.20 * Preference weight
    assert subsequent_evals["shap"]["norm_score"] > initial_evals["shap"]["norm_score"]
    # Simple summary score must have decreased
    assert subsequent_evals["simple_summary"]["norm_score"] < initial_evals["simple_summary"]["norm_score"]

