"""
Cognitive-Utility-Aware Adaptive XAI Framework
Configuration and constants aligned with the submitted research paper.
"""

from typing import Dict, Any

SEED = 42

# Objective Function Weights (Equation 1 from research paper):
# S(e, u) = 0.35 * U(e, u) + 0.25 * F(e) + 0.20 * P(e, u) - 0.15 * C(e) - 0.05 * K(e)
WEIGHTS = {
    "utility": 0.35,      # w_U
    "fidelity": 0.25,     # w_F
    "preference": 0.20,   # w_P
    "cognitive_cost": 0.15, # w_C
    "complexity": 0.05    # w_K
}

# Normalization offset (Equation 2 from research paper):
# Snorm = clamp(S + 0.20, 0, 1)
SCORE_OFFSET = 0.20

# Table 5: Configured candidate estimates of cognitive cost and structural complexity
# Note: These are researcher-configured computational estimates, not measured human effort.
CANDIDATE_SPECS: Dict[str, Dict[str, Any]] = {
    "simple_summary": {
        "name": "Simple Summary",
        "description": "Natural language summary of the model prediction and primary risk driver.",
        "cost": 0.18,
        "complexity": 0.15,
        "badge": "Low Cognitive Burden"
    },
    "feature_importance": {
        "name": "Feature Importance",
        "description": "Global Random Forest Gini impurity reduction across all training trees.",
        "cost": 0.38,
        "complexity": 0.35,
        "badge": "Global Forest Overview"
    },
    "shap": {
        "name": "SHAP",
        "description": "Exact Shapley additive local feature attributions on prediction probability scale.",
        "cost": 0.62,
        "complexity": 0.65,
        "badge": "Local Additive Attribution"
    },
    "lime": {
        "name": "LIME",
        "description": "Local interpretable surrogate regression approximating model behavior near applicant.",
        "cost": 0.55,
        "complexity": 0.55,
        "badge": "Local Surrogate Fit"
    },
    "counterfactual": {
        "name": "Counterfactual",
        "description": "Minimal observed feature modifications that flip the predicted credit-risk classification.",
        "cost": 0.45,
        "complexity": 0.40,
        "badge": "Recourse / What-If"
    },
    "technical_explanation": {
        "name": "Technical Explanation",
        "description": "Ensemble diagnostics: tree agreement, probability variance, log-odds, threshold margin.",
        "cost": 0.78,
        "complexity": 0.82,
        "badge": "Ensemble Diagnostics"
    }
}

# Configured Task Utilities U(e, u) mapped to conversational intents
INTENT_UTILITIES: Dict[str, Dict[str, float]] = {
    "explain_simply": {
        "label": "Explain simply (plain language)",
        "simple_summary": 0.95,
        "counterfactual": 0.50,
        "feature_importance": 0.40,
        "shap": 0.30,
        "lime": 0.30,
        "technical_explanation": 0.10
    },
    "why_prediction": {
        "label": "Why did the model make this prediction?",
        "shap": 0.95,
        "simple_summary": 0.85,
        "lime": 0.80,
        "feature_importance": 0.60,
        "counterfactual": 0.45,
        "technical_explanation": 0.30
    },
    "features_influence": {
        "label": "Which features influenced this prediction?",
        "shap": 0.95,
        "feature_importance": 0.90,
        "lime": 0.85,
        "simple_summary": 0.40,
        "technical_explanation": 0.30,
        "counterfactual": 0.30
    },
    "alter_prediction": {
        "label": "What changes could alter the prediction?",
        "counterfactual": 0.98,
        "simple_summary": 0.50,
        "shap": 0.40,
        "lime": 0.40,
        "feature_importance": 0.30,
        "technical_explanation": 0.20
    },
    "technical_details": {
        "label": "Show technical diagnostics & ensemble details",
        "technical_explanation": 0.95,
        "shap": 0.75,
        "lime": 0.60,
        "feature_importance": 0.50,
        "simple_summary": 0.20,
        "counterfactual": 0.30
    },
    "general_overview": {
        "label": "Provide an overview of the decision",
        "simple_summary": 0.80,
        "shap": 0.75,
        "feature_importance": 0.75,
        "lime": 0.65,
        "counterfactual": 0.55,
        "technical_explanation": 0.40
    }
}

# Personalization Feedback Update Hyperparameters
FEEDBACK_ALPHA = 0.18        # Step size for Useful / Not Useful
FEEDBACK_DAMPING = 0.10      # Step size for Explain Differently
INITIAL_PREFERENCE = 0.50    # Neutral starting preference

# Historical Paper Results (Submitted Chapter Reported Values - Tables 2, 3, 4, 6)
PAPER_REPORTED_RESULTS = {
    "metrics": {
        "holdout_cases": 200,
        "accuracy": 73.0,
        "precision_good": 83.1,
        "recall_good": 77.1,
        "f1_good": 80.0,
        "roc_auc": 0.792
    },
    "confusion_matrix": {
        "actual_bad_pred_bad": 38,
        "actual_bad_pred_good": 22,
        "actual_good_pred_bad": 32,
        "actual_good_pred_good": 108
    },
    "top_features": [
        {"feature": "Checking Status", "importance": 19.8},
        {"feature": "Credit Amount", "importance": 9.7},
        {"feature": "Duration", "importance": 8.2},
        {"feature": "Purpose", "importance": 8.2},
        {"feature": "Age", "importance": 7.1},
        {"feature": "Credit History", "importance": 6.7},
        {"feature": "Savings Status", "importance": 5.8},
        {"feature": "Employment", "importance": 4.8}
    ],
    "selector_activity": {
        "predictions_evaluated": 270,
        "candidate_records": 3674,
        "recorded_feedback_ratings": 120,
        "active_conversations_30d": 107,
        "tracked_selector_requests": 145,
        "adaptive_requests": 133,
        "static_requests": 6,
        "full_requests": 6,
        "adaptive_mean_objective": 0.796,
        "static_mean_objective": 0.505,
        "full_mean_objective": "Not applicable"
    }
}
