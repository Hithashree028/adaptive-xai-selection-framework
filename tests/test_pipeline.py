"""
Tests for ML Pipeline: Dataset loading, preprocessing, model fitting,
metrics evaluation, probability constraints, and global feature importance.
"""

import pytest
import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml_pipeline import pipeline_singleton

def test_pipeline_initialization():
    pipeline_singleton.initialize()
    assert pipeline_singleton._is_initialized
    assert pipeline_singleton.X is not None
    assert len(pipeline_singleton.X) == 1000
    assert len(pipeline_singleton.numeric_cols) == 7
    assert len(pipeline_singleton.categorical_cols) == 13

def test_train_test_split():
    pipeline_singleton.initialize()
    assert len(pipeline_singleton.X_train) == 800
    assert len(pipeline_singleton.X_test) == 200
    assert len(pipeline_singleton.y_train) == 800
    assert len(pipeline_singleton.y_test) == 200

def test_holdout_metrics():
    pipeline_singleton.initialize()
    m = pipeline_singleton.holdout_metrics
    assert "accuracy" in m
    assert "precision_good" in m
    assert "recall_good" in m
    assert "f1_good" in m
    assert "roc_auc" in m
    assert "confusion_matrix" in m
    
    # Check bounds
    assert 65.0 <= m["accuracy"] <= 85.0
    assert 70.0 <= m["precision_good"] <= 90.0
    assert 70.0 <= m["recall_good"] <= 90.0
    assert 70.0 <= m["f1_good"] <= 90.0
    assert 0.70 <= m["roc_auc"] <= 0.90
    
    cm = m["confusion_matrix"]
    total = cm["bad_pred_bad"] + cm["bad_pred_good"] + cm["good_pred_bad"] + cm["good_pred_good"]
    assert total == 200

def test_global_importance():
    pipeline_singleton.initialize()
    imp = pipeline_singleton.global_importance
    assert len(imp) == 20
    # Total percentage should sum to approximately 100
    total_pct = sum(item["importance_pct"] for item in imp)
    assert 99.0 <= total_pct <= 101.0
    
    top_feature = imp[0]["feature"]
    assert top_feature in ["checking_status", "credit_amount", "duration"]

def test_prediction_output():
    pipeline_singleton.initialize()
    presets = pipeline_singleton.get_sample_presets()
    paper_case = presets["paper_case"]["data"]
    
    res = pipeline_singleton.predict_instance(paper_case)
    assert "predicted_class" in res
    assert "prob_good" in res
    assert "prob_bad" in res
    assert res["predicted_class"] in ["Good Credit Risk", "Bad Credit Risk"]
    assert abs((res["prob_good"] + res["prob_bad"]) - 1.0) < 1e-4
    
    # Paper case specifies high risk
    assert res["prob_bad"] > 0.50
    assert res["predicted_class"] == "Bad Credit Risk"
