"""
Candidate 5: Counterfactual Explainer.
Searches for realistic observed attribute changes that flip the model's classification.
Validates the flipped prediction directly through the full pipeline.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
from app.config import SEED

class CounterfactualExplainer:
    def __init__(self, pipeline_wrapper):
        self.pw = pipeline_wrapper
        self.rng = np.random.default_rng(SEED)

    def explain(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        self.pw.initialize()
        
        orig_class = pred_result["predicted_class"]
        orig_is_good = pred_result["is_good_risk"]
        orig_target_code = 1 if orig_is_good else 0
        desired_target_code = 0 if orig_is_good else 1
        
        feature_names = list(self.pw.X.columns)
        orig_series = pd.Series(input_row)[feature_names]
        
        # Donors from training data with desired class
        target_train_mask = (self.pw.y_train == desired_target_code)
        if target_train_mask.sum() > 0:
            donor_pool = self.pw.X_train[target_train_mask]
        else:
            donor_pool = self.pw.X_train
            
        candidate_found = False
        valid_prediction_flip = False
        changed_details = []
        best_candidate_row = None
        best_pred_result = None
        attempts_used = 0
        max_changes = 4
        attempts_per_level = 100
        
        # Priority order of attributes often inspected in credit evaluation
        priority_features = [
            "checking_status", "duration", "credit_amount", "savings_status",
            "credit_history", "employment", "installment_commitment", "housing"
        ]
        other_features = [f for f in feature_names if f not in priority_features]
        candidate_feature_pool = priority_features + other_features
        
        for n_changes in range(1, max_changes + 1):
            if candidate_found:
                break
                
            for _ in range(attempts_per_level):
                attempts_used += 1
                donor_idx = int(self.rng.integers(0, len(donor_pool)))
                donor_row = donor_pool.iloc[donor_idx]
                
                # Bias selection slightly toward priority attributes
                if n_changes == 1:
                    chosen_feats = [self.rng.choice(priority_features[:5])]
                else:
                    chosen_feats = list(self.rng.choice(candidate_feature_pool, size=n_changes, replace=False))
                    
                cand_series = orig_series.copy()
                for feat in chosen_feats:
                    cand_series[feat] = donor_row[feat]
                    
                # Identify actual differences
                diffs = [
                    f for f in feature_names 
                    if str(cand_series[f]) != str(orig_series[f])
                ]
                if not diffs:
                    continue
                    
                # Evaluate via pipeline
                test_pred = self.pw.predict_instance(cand_series.to_dict())
                if test_pred["is_good_risk"] != orig_is_good:
                    candidate_found = True
                    best_candidate_row = cand_series
                    best_pred_result = test_pred
                    changed_details = [
                        {
                            "feature": f,
                            "original_value": str(orig_series[f]),
                            "counterfactual_value": str(cand_series[f])
                        }
                        for f in diffs
                    ]
                    break

        if candidate_found and best_candidate_row is not None:
            # Independent revalidation step
            reval_pred = self.pw.predict_instance(best_candidate_row.to_dict())
            valid_prediction_flip = (reval_pred["is_good_risk"] != orig_is_good)
            cf_pred_class = reval_pred["predicted_class"]
            cf_prob_good = reval_pred["prob_good"]
            cf_prob_bad = reval_pred["prob_bad"]
        else:
            valid_prediction_flip = False
            cf_pred_class = orig_class
            cf_prob_good = pred_result["prob_good"]
            cf_prob_bad = pred_result["prob_bad"]

        # Fidelity metric: 1.0 if class flip revalidated; 0.0 otherwise
        fidelity = 1.0 if valid_prediction_flip else 0.0
        
        return {
            "type": "counterfactual",
            "title": "Counterfactual Recourse Explanation",
            "candidate_found": candidate_found,
            "valid_prediction_flip": valid_prediction_flip,
            "original_prediction": orig_class,
            "counterfactual_prediction": cf_pred_class,
            "original_prob_good": pred_result["prob_good"],
            "counterfactual_prob_good": cf_prob_good,
            "original_prob_bad": pred_result["prob_bad"],
            "counterfactual_prob_bad": cf_prob_bad,
            "changed_feature_count": len(changed_details),
            "changed_features": changed_details,
            "attempts_used": attempts_used,
            "fidelity": fidelity,
            "fidelity_description": f"Verified prediction flip via pipeline: {valid_prediction_flip} ({len(changed_details)} features modified).",
            "caveat": "A counterfactual prediction flip demonstrates model boundary sensitivity. It does not establish that suggested modifications are feasible, realistic, or sufficient for actual loan approval in practice."
        }
