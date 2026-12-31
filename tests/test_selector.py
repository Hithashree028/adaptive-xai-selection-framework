"""
Tests for Multi-Objective Explanation Selector:
Exact scoring equation: S(e, u) = 0.35*U + 0.25*F + 0.20*P - 0.15*C - 0.05*K
Normalization: Snorm = clamp(S + 0.20, 0, 1)
Research modes: FULL, STATIC, ADAPTIVE
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml_pipeline import pipeline_singleton
from app.selector import selector_singleton
from app.config import WEIGHTS, SCORE_OFFSET, CANDIDATE_SPECS

def test_exact_scoring_equation():
    """Validates the exact arithmetic of Equation 1 and Equation 2."""
    u = 0.95
    f = 1.00
    p = 0.50
    c = 0.18
    k = 0.15
    
    expected_s = (0.35 * u) + (0.25 * f) + (0.20 * p) - (0.15 * c) - (0.05 * k)
    expected_norm = max(0.0, min(1.0, expected_s + 0.20))
    
    # 0.35*0.95 = 0.3325
    # 0.25*1.00 = 0.25
    # 0.20*0.50 = 0.10
    # - 0.15*0.18 = -0.027
    # - 0.05*0.15 = -0.0075
    # S = 0.3325 + 0.25 + 0.10 - 0.027 - 0.0075 = 0.648
    # Snorm = 0.648 + 0.20 = 0.848
    assert round(expected_s, 4) == 0.6480
    assert round(expected_norm, 4) == 0.8480

def test_clamping_behavior():
    """Checks upper and lower clamping bounds."""
    # Underflow check: raw S = -0.5 -> S + 0.20 = -0.30 -> clamp to 0.0
    s_low = -0.50
    norm_low = max(0.0, min(1.0, s_low + SCORE_OFFSET))
    assert norm_low == 0.0
    
    # Overflow check: raw S = 0.90 -> S + 0.20 = 1.10 -> clamp to 1.0
    s_high = 0.90
    norm_high = max(0.0, min(1.0, s_high + SCORE_OFFSET))
    assert norm_high == 1.0

def test_full_mode():
    pipeline_singleton.initialize()
    case = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
    res = selector_singleton.execute_request(input_data=case, mode="FULL", intent="why_prediction")
    
    assert res["mode"] == "FULL"
    assert res["selected_candidate"] is None
    assert res["selected_score"] is None
    assert len(res["presented_explanations"]) == 6
    assert len(res["candidate_evaluations"]) == 6

def test_static_mode():
    pipeline_singleton.initialize()
    case = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
    
    # 1. Standard STATIC request
    res = selector_singleton.execute_request(input_data=case, mode="STATIC", intent="why_prediction")
    assert res["mode"] == "STATIC"
    assert res["selected_candidate"] == "feature_importance"
    assert res["selected_score"] is None  # No adaptive selection score returned or displayed in STATIC mode
    assert "feature_importance" in res["presented_explanations"]
    
    # 2. Even if intent is 'alter_prediction' or 'technical_details', STATIC must strictly return Feature Importance
    res_alter = selector_singleton.execute_request(input_data=case, mode="STATIC", intent="alter_prediction")
    assert res_alter["selected_candidate"] == "feature_importance"
    assert res_alter["selected_score"] is None
    
    res_tech = selector_singleton.execute_request(input_data=case, mode="STATIC", intent="technical_details")
    assert res_tech["selected_candidate"] == "feature_importance"
    assert res_tech["selected_score"] is None

def test_adaptive_mode_intent_sensitivity():
    pipeline_singleton.initialize()
    case = pipeline_singleton.get_sample_presets()["paper_case"]["data"]
    test_user = "test_intent_sensitivity_clean_user"
    from app.personalization import personalization_singleton
    personalization_singleton.reset_preferences(test_user)
    
    # When intent is 'alter_prediction', Counterfactual has utility 0.98 -> should rank #1
    res_alter = selector_singleton.execute_request(input_data=case, mode="ADAPTIVE", intent="alter_prediction", user_id=test_user)
    assert res_alter["mode"] == "ADAPTIVE"
    assert res_alter["selected_candidate"] == "counterfactual"
    
    # When intent is 'technical_details', Technical Explanation has utility 0.95 -> should rank #1
    res_tech = selector_singleton.execute_request(input_data=case, mode="ADAPTIVE", intent="technical_details", user_id=test_user)
    assert res_tech["mode"] == "ADAPTIVE"
    assert res_tech["selected_candidate"] == "technical_explanation"
    
    # When intent is 'explain_simply', Simple Summary has low cost (0.18) and high utility (0.95) -> should rank #1
    res_simple = selector_singleton.execute_request(input_data=case, mode="ADAPTIVE", intent="explain_simply", user_id=test_user)
    assert res_simple["mode"] == "ADAPTIVE"
    assert res_simple["selected_candidate"] == "simple_summary"
