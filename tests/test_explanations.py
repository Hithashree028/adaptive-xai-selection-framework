"""
Tests for all six explanation candidates:
1. Simple Summary
2. Feature Importance
3. SHAP (with additive reconstruction check)
4. LIME (with local surrogate R²)
5. Counterfactual (with prediction-flip revalidation)
6. Technical Explanation (tree agreement, log-odds, variance)
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml_pipeline import pipeline_singleton
from app.explanations.summary_explainer import SimpleSummaryExplainer
from app.explanations.importance_explainer import FeatureImportanceExplainer
from app.explanations.shap_explainer import ShapExplainer
from app.explanations.lime_explainer import LimeExplainer
from app.explanations.counterfactual_explainer import CounterfactualExplainer
from app.explanations.technical_explainer import TechnicalExplainer

@pytest.fixture(scope="module")
def setup_pipeline():
    pipeline_singleton.initialize()
    presets = pipeline_singleton.get_sample_presets()
    paper_case = presets["paper_case"]["data"]
    pred_res = pipeline_singleton.predict_instance(paper_case)
    return paper_case, pred_res

def test_simple_summary(setup_pipeline):
    paper_case, pred_res = setup_pipeline
    explainer = SimpleSummaryExplainer()
    res = explainer.explain(paper_case, pred_res)
    
    assert res["type"] == "simple_summary"
    assert "headline" in res
    assert "summary_text" in res
    assert len(res["key_factors"]) > 0
    assert res["fidelity"] == 1.0

def test_feature_importance(setup_pipeline):
    paper_case, _ = setup_pipeline
    explainer = FeatureImportanceExplainer()
    res = explainer.explain(pipeline_singleton.global_importance, paper_case)
    
    assert res["type"] == "feature_importance"
    assert len(res["top_features"]) == 10
    assert res["fidelity"] == 0.85
    assert "Gini" in res["title"]

def test_shap_additivity_and_reconstruction(setup_pipeline):
    paper_case, pred_res = setup_pipeline
    explainer = ShapExplainer(pipeline_singleton)
    res = explainer.explain(paper_case, pred_res)
    
    assert res["type"] == "shap"
    assert "base_value" in res
    assert "reconstructed_prob" in res
    assert "actual_model_prob" in res
    assert "reconstruction_error" in res
    
    # SHAP additivity reconstruction: base_value + sum(shap_values) == actual_prob
    assert res["is_additive_valid"] is True
    assert res["reconstruction_error"] < 0.01
    assert res["fidelity"] >= 0.90
    assert len(res["top_attributions"]) > 0

def test_lime_surrogate_and_r2(setup_pipeline):
    paper_case, pred_res = setup_pipeline
    explainer = LimeExplainer(pipeline_singleton)
    res = explainer.explain(paper_case, pred_res)
    
    assert res["type"] == "lime"
    assert "local_r2" in res
    assert "fidelity" in res
    assert len(res["local_rules"]) > 0
    # Clamped fidelity in [0, 1]
    assert 0.0 <= res["fidelity"] <= 1.0

def test_counterfactual_validation(setup_pipeline):
    paper_case, pred_res = setup_pipeline
    explainer = CounterfactualExplainer(pipeline_singleton)
    res = explainer.explain(paper_case, pred_res)
    
    assert res["type"] == "counterfactual"
    assert "candidate_found" in res
    assert "valid_prediction_flip" in res
    
    if res["candidate_found"]:
        # When a candidate is found, revalidation must show prediction flip
        assert res["valid_prediction_flip"] is True
        assert res["original_prediction"] != res["counterfactual_prediction"]
        assert res["changed_feature_count"] > 0
        assert res["fidelity"] == 1.0
    else:
        assert res["fidelity"] == 0.0

def test_technical_explanation_diagnostics(setup_pipeline):
    paper_case, pred_res = setup_pipeline
    explainer = TechnicalExplainer(pipeline_singleton)
    res = explainer.explain(paper_case, pred_res)
    
    assert res["type"] == "technical_explanation"
    assert res["ensemble_size"] == 50
    assert 0.0 <= res["tree_agreement_pct"] <= 100.0
    assert res["good_risk_votes"] + res["bad_risk_votes"] == 50
    assert "tree_prob_variance" in res
    assert "threshold_margin" in res
    assert "log_odds" in res
    assert res["fidelity"] >= 0.80
