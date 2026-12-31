"""
Candidate 3: SHAP Explainer.
Computes Shapley Additive exPlanations using TreeSHAP on the Random Forest ensemble.
Validates additive reconstruction on the Good Credit Risk probability scale.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
import shap

class ShapExplainer:
    def __init__(self, pipeline_wrapper):
        self.pw = pipeline_wrapper
        self.explainer: Optional[shap.TreeExplainer] = None
        self._initialized = False

    def _ensure_explainer(self):
        if not self._initialized:
            self.pw.initialize()
            self.explainer = shap.TreeExplainer(self.pw.classifier)
            self._initialized = True

    def explain(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_explainer()
        
        row_df = pd.DataFrame([input_row])[self.pw.X.columns]
        for c in self.pw.numeric_cols:
            row_df[c] = pd.to_numeric(row_df[c], errors="coerce").fillna(self.pw.X_train[c].median())
        for c in self.pw.categorical_cols:
            row_df[c] = row_df[c].astype(str)
            
        # Transform via preprocessor
        transformed_row = self.pw.preprocessor.transform(row_df)
        
        # TreeSHAP values
        raw_shap = self.explainer.shap_values(transformed_row)
        expected_values = self.explainer.expected_value
        
        # Handle format differences across SHAP versions for binary classification
        if isinstance(raw_shap, list):
            # list of length 2 [class 0, class 1]
            good_shap_vals = np.asarray(raw_shap[1][0], dtype=float)
            base_value = float(expected_values[1]) if isinstance(expected_values, (list, np.ndarray)) else float(expected_values)
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            # shape: (n_samples, n_features, n_classes)
            good_shap_vals = np.asarray(raw_shap[0, :, 1], dtype=float)
            base_value = float(expected_values[1]) if isinstance(expected_values, (list, np.ndarray)) else float(expected_values)
        else:
            good_shap_vals = np.asarray(raw_shap[0], dtype=float)
            base_value = float(expected_values[0]) if isinstance(expected_values, (list, np.ndarray)) else float(expected_values)
            
        # Map transformed feature attributions back to the 20 original features
        ohe = self.pw.preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_feat_names = ohe.get_feature_names_out(self.pw.categorical_cols)
        all_feat_names = list(self.pw.numeric_cols) + list(cat_feat_names)
        
        feature_attributions: Dict[str, float] = {}
        for feat_name, sv in zip(all_feat_names, good_shap_vals):
            orig_col = None
            for col in self.pw.X.columns:
                if feat_name == col or feat_name.startswith(col + "_"):
                    orig_col = col
                    break
            if orig_col is None:
                orig_col = feat_name
            feature_attributions[orig_col] = feature_attributions.get(orig_col, 0.0) + float(sv)
            
        # Additivity verification: f(x) = base_value + sum(shap_values)
        actual_good_prob = float(pred_result["prob_good"])
        reconstructed_good_prob = float(base_value + np.sum(good_shap_vals))
        recon_error = abs(reconstructed_good_prob - actual_good_prob)
        is_additive = recon_error < 0.01
        
        # Fidelity metric: high fidelity when additive reconstruction error is near zero
        fidelity = max(0.0, min(1.0, 1.0 - (recon_error * 10.0)))
        
        # Sort contributions
        sorted_contribs = sorted(feature_attributions.items(), key=lambda x: abs(x[1]), reverse=True)
        positive_factors = [
            {"feature": k, "attribution": round(v, 4), "direction": "Increases Good Risk Probability", "applicant_value": str(input_row.get(k, ""))}
            for k, v in sorted_contribs if v > 0.001
        ]
        negative_factors = [
            {"feature": k, "attribution": round(v, 4), "direction": "Decreases Good Risk Probability", "applicant_value": str(input_row.get(k, ""))}
            for k, v in sorted_contribs if v < -0.001
        ]
        
        all_attributions = [
            {
                "feature": k,
                "attribution": round(v, 4),
                "abs_attribution": round(abs(v), 4),
                "impact": "Positive (Toward Good Risk)" if v > 0 else "Negative (Toward Bad Risk)",
                "applicant_value": str(input_row.get(k, ""))
            }
            for k, v in sorted_contribs
        ]
        
        return {
            "type": "shap",
            "title": "SHAP Local Additive Attribution",
            "base_value": round(base_value, 4),
            "reconstructed_prob": round(reconstructed_good_prob, 4),
            "actual_model_prob": round(actual_good_prob, 4),
            "reconstruction_error": round(recon_error, 6),
            "is_additive_valid": bool(is_additive),
            "fidelity": round(fidelity, 4),
            "fidelity_description": f"Additive reconstruction check on P(Good Risk): error = {recon_error:.6f} (Fidelity: {fidelity:.3f}).",
            "positive_factors": positive_factors[:5],
            "negative_factors": negative_factors[:5],
            "top_attributions": all_attributions[:10],
            "caveat": "SHAP values represent additive contributions to the model's Good Credit probability under the current training distribution. They describe model behavior, not physical causality."
        }
