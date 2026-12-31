"""
Multi-Objective Explanation Selector.
Implements the exact scoring equation and three research modes (FULL, STATIC, ADAPTIVE)
from the research paper.
"""

from typing import Dict, Any, List, Optional
import uuid
from app.config import WEIGHTS, SCORE_OFFSET, CANDIDATE_SPECS, INTENT_UTILITIES
from app.db import (
    get_user_preferences, record_selector_request, record_prediction
)
from app.ml_pipeline import pipeline_singleton
from app.explanations.summary_explainer import SimpleSummaryExplainer
from app.explanations.importance_explainer import FeatureImportanceExplainer
from app.explanations.shap_explainer import ShapExplainer
from app.explanations.lime_explainer import LimeExplainer
from app.explanations.counterfactual_explainer import CounterfactualExplainer
from app.explanations.technical_explainer import TechnicalExplainer

class ExplanationSelector:
    def __init__(self):
        self.summary_exp = SimpleSummaryExplainer()
        self.importance_exp = FeatureImportanceExplainer()
        self.shap_exp = ShapExplainer(pipeline_singleton)
        self.lime_exp = LimeExplainer(pipeline_singleton)
        self.cf_exp = CounterfactualExplainer(pipeline_singleton)
        self.tech_exp = TechnicalExplainer(pipeline_singleton)

    def generate_all_explanations(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        """Generates all six functional explanation candidates."""
        pipeline_singleton.initialize()
        
        explanations = {
            "simple_summary": self.summary_exp.explain(input_row, pred_result),
            "feature_importance": self.importance_exp.explain(pipeline_singleton.global_importance, input_row),
            "shap": self.shap_exp.explain(input_row, pred_result),
            "lime": self.lime_exp.explain(input_row, pred_result),
            "counterfactual": self.cf_exp.explain(input_row, pred_result),
            "technical_explanation": self.tech_exp.explain(input_row, pred_result)
        }
        return explanations

    def evaluate_candidates(
        self,
        explanations: Dict[str, Any],
        intent: str,
        user_prefs: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Evaluates each candidate using Equation (1) and Equation (2) from the paper:
        S(e, u) = 0.35*U(e, u) + 0.25*F(e) + 0.20*P(e, u) - 0.15*C(e) - 0.05*K(e)
        S_norm = clamp(S + 0.20, 0, 1)
        """
        intent_mapping = INTENT_UTILITIES.get(intent, INTENT_UTILITIES["why_prediction"])
        evaluated = []

        for c_type, specs in CANDIDATE_SPECS.items():
            exp_obj = explanations.get(c_type, {})
            
            # 1. Utility U(e, u)
            u = float(intent_mapping.get(c_type, 0.40))
            
            # 2. Fidelity F(e)
            f = float(exp_obj.get("fidelity", 0.70))
            
            # 3. Preference P(e, u)
            p = float(user_prefs.get(c_type, 0.50))
            
            # 4. Cognitive Cost C(e)
            c = float(specs["cost"])
            
            # 5. Complexity K(e)
            k = float(specs["complexity"])
            
            # Eligibility verification
            is_eligible = True
            eligibility_note = "Passed eligibility validation"
            if c_type == "counterfactual" and not exp_obj.get("valid_prediction_flip", False):
                is_eligible = False
                eligibility_note = "Failed eligibility: No valid prediction flip found"
            
            # Raw Objective Score (Equation 1)
            raw_s = (
                WEIGHTS["utility"] * u +
                WEIGHTS["fidelity"] * f +
                WEIGHTS["preference"] * p -
                WEIGHTS["cognitive_cost"] * c -
                WEIGHTS["complexity"] * k
            )
            
            # Normalized Score (Equation 2)
            s_norm = max(0.0, min(1.0, raw_s + SCORE_OFFSET))
            
            # Selection reason string
            reason = (
                f"U={u:.2f} (weight 0.35) + F={f:.2f} (weight 0.25) + P={p:.2f} (weight 0.20) "
                f"- C={c:.2f} (weight 0.15) - K={k:.2f} (weight 0.05) = raw {raw_s:.3f} -> norm {s_norm:.3f}"
            )
            
            evaluated.append({
                "candidate_type": c_type,
                "name": specs["name"],
                "description": specs["description"],
                "badge": specs["badge"],
                "utility": round(u, 4),
                "fidelity": round(f, 4),
                "preference": round(p, 4),
                "cognitive_cost": round(c, 4),
                "complexity": round(k, 4),
                "raw_score": round(raw_s, 4),
                "norm_score": round(s_norm, 4) if is_eligible else 0.0,
                "is_eligible": is_eligible,
                "eligibility_note": eligibility_note,
                "selection_reason": reason,
                "explanation_data": exp_obj
            })
            
        # Rank candidates by normalized score descending
        evaluated.sort(key=lambda x: (x["is_eligible"], x["norm_score"]), reverse=True)
        for idx, item in enumerate(evaluated):
            item["rank_order"] = idx + 1
            
        return evaluated

    def execute_request(
        self,
        input_data: Dict[str, Any],
        mode: str = "ADAPTIVE",
        intent: str = "why_prediction",
        user_id: str = "default_user"
    ) -> Dict[str, Any]:
        """
        Executes an explanation request across one of the three research modes:
        - FULL: Presents all eligible candidates together.
        - STATIC: Employs fixed Feature Importance policy.
        - ADAPTIVE: Ranks eligible candidates via multi-objective score and selects top candidate.
        """
        pipeline_singleton.initialize()
        
        # 1. Run prediction
        pred_result = pipeline_singleton.predict_instance(input_data)
        pred_id = str(uuid.uuid4())
        record_prediction(
            pred_id,
            input_data,
            pred_result["predicted_class"],
            pred_result["prob_good"],
            pred_result["prob_bad"]
        )
        
        # 2. Get user preferences
        user_prefs = get_user_preferences(user_id)
        
        # 3. Generate explanation candidates
        explanations = self.generate_all_explanations(input_data, pred_result)
        
        # 4. Evaluate candidates under current intent & preferences
        candidate_evals = self.evaluate_candidates(explanations, intent, user_prefs)
        
        request_id = str(uuid.uuid4())
        mode_upper = mode.upper()
        
        if mode_upper == "FULL":
            selected_cand = None
            selected_score = None
            selected_explanation = None
            mode_description = "FULL Mode: Presenting all 6 explanation candidates simultaneously without individual ranking preference."
            presented_explanations = explanations
            
        elif mode_upper == "STATIC":
            selected_cand = "feature_importance"
            fi_eval = next((c for c in candidate_evals if c["candidate_type"] == "feature_importance"), None)
            persisted_score = fi_eval["norm_score"] if fi_eval else 0.505
            selected_score = None  # No adaptive selection score returned or displayed in STATIC mode
            selected_explanation = explanations["feature_importance"]
            mode_description = "STATIC Mode: Fixed policy presenting Feature Importance for every request regardless of intent or preference."
            presented_explanations = {"feature_importance": explanations["feature_importance"]}
            
        else: # ADAPTIVE
            mode_upper = "ADAPTIVE"
            # Top ranked eligible candidate
            top_cand = next((c for c in candidate_evals if c["is_eligible"]), candidate_evals[0])
            selected_cand = top_cand["candidate_type"]
            selected_score = top_cand["norm_score"]
            selected_explanation = explanations[selected_cand]
            mode_description = f"ADAPTIVE Mode: Evaluated multi-objective trade-offs and selected '{top_cand['name']}' (Norm Score: {selected_score:.3f}, Rank #1)."
            presented_explanations = {selected_cand: selected_explanation}

        # 5. Record request and candidate evaluations into SQLite persistence
        record_selector_request(
            request_id=request_id,
            prediction_id=pred_id,
            user_id=user_id,
            mode=mode_upper,
            intent=intent,
            selected_candidate=selected_cand,
            selected_score=persisted_score if mode_upper == "STATIC" else selected_score,
            candidate_evals=candidate_evals
        )

        return {
            "request_id": request_id,
            "prediction_id": pred_id,
            "user_id": user_id,
            "mode": mode_upper,
            "mode_description": mode_description,
            "intent": intent,
            "intent_label": INTENT_UTILITIES.get(intent, {}).get("label", intent),
            "prediction": pred_result,
            "selected_candidate": selected_cand,
            "selected_score": selected_score,
            "selected_explanation": selected_explanation,
            "presented_explanations": explanations if mode_upper in ["FULL", "ADAPTIVE"] else presented_explanations,
            "candidate_evaluations": candidate_evals,
            "current_user_preferences": user_prefs,
            "weights": WEIGHTS,
            "normalization_offset": SCORE_OFFSET
        }

selector_singleton = ExplanationSelector()
