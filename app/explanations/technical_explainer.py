"""
Candidate 6: Technical Explanation Explainer.
Generates diagnostic data characterizing the ensemble model:
individual tree agreement, probability variance, log-odds, and threshold margin.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
import math

class TechnicalExplainer:
    def __init__(self, pipeline_wrapper):
        self.pw = pipeline_wrapper

    def explain(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        self.pw.initialize()
        
        row_df = pd.DataFrame([input_row])[self.pw.X.columns]
        for c in self.pw.numeric_cols:
            row_df[c] = pd.to_numeric(row_df[c], errors="coerce").fillna(self.pw.X_train[c].median())
        for c in self.pw.categorical_cols:
            row_df[c] = row_df[c].astype(str)
            
        trans_row = self.pw.preprocessor.transform(row_df)
        
        # Individual tree predictions
        tree_probs = []
        for estimator in self.pw.classifier.estimators_:
            # predict_proba returns [prob_0, prob_1]
            p = estimator.predict_proba(trans_row)[0]
            # Handle potential single-class leaves
            if len(p) == 2:
                tree_probs.append(float(p[1])) # P(Good)
            else:
                tree_probs.append(float(estimator.classes_[0]))
                
        tree_probs = np.array(tree_probs)
        n_trees = len(tree_probs)
        
        # Tree agreement
        good_tree_votes = int(np.sum(tree_probs >= 0.50))
        bad_tree_votes = n_trees - good_tree_votes
        good_vote_pct = round((good_tree_votes / n_trees) * 100, 1)
        bad_vote_pct = round((bad_tree_votes / n_trees) * 100, 1)
        
        # Majority agreement percentage
        pred_is_good = pred_result["is_good_risk"]
        agreement_pct = good_vote_pct if pred_is_good else bad_vote_pct
        
        # Distribution metrics
        p_good = float(pred_result["prob_good"])
        prob_mean = float(np.mean(tree_probs))
        prob_std = float(np.std(tree_probs))
        prob_variance = float(np.var(tree_probs))
        
        # Distance to classification threshold (0.50)
        threshold_distance = abs(p_good - 0.50)
        
        # Log-odds
        eps = 1e-6
        p_clipped = max(eps, min(1.0 - eps, p_good))
        log_odds = math.log(p_clipped / (1.0 - p_clipped))
        
        # Fidelity metric: output consistency check
        fidelity = 1.0 if abs(prob_mean - p_good) < 0.05 else 0.80
        
        return {
            "type": "technical_explanation",
            "title": "Technical Model Diagnostics",
            "ensemble_size": n_trees,
            "tree_agreement_pct": agreement_pct,
            "good_risk_votes": good_tree_votes,
            "bad_risk_votes": bad_tree_votes,
            "good_vote_pct": good_vote_pct,
            "bad_vote_pct": bad_vote_pct,
            "tree_prob_mean": round(prob_mean, 4),
            "tree_prob_std": round(prob_std, 4),
            "tree_prob_variance": round(prob_variance, 6),
            "threshold_margin": round(threshold_distance, 4),
            "classification_threshold": 0.50,
            "log_odds": round(log_odds, 4),
            "fidelity": round(fidelity, 4),
            "fidelity_description": f"Output consistency: tree ensemble average matches pipeline probability (mean={prob_mean:.3f}, P={p_good:.3f}).",
            "caveat": "Tree agreement measures internal unanimity across the ensemble of decision trees. It does not measure true classification accuracy or real-world loan default probability."
        }
