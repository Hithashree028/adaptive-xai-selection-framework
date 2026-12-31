"""
Candidate 4: LIME Explainer.
Generates local surrogate explanations using LimeTabularExplainer.
Computes and reports local surrogate R² fidelity.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from app.config import SEED

class LimeExplainer:
    def __init__(self, pipeline_wrapper):
        self.pw = pipeline_wrapper
        self.explainer: Optional[LimeTabularExplainer] = None
        self.encoders: Dict[str, Dict[int, str]] = {}
        self.cat_mappings: Dict[str, Dict[str, int]] = {}
        self.encoded_train: Optional[np.ndarray] = None
        self._initialized = False

    def _ensure_explainer(self):
        if not self._initialized:
            self.pw.initialize()
            
            combined = pd.concat([self.pw.X_train, self.pw.X_test], axis=0)
            encoded = pd.DataFrame(index=combined.index)
            
            for col in self.pw.X.columns:
                if col in self.pw.numeric_cols:
                    med = float(self.pw.X_train[col].median())
                    encoded[col] = pd.to_numeric(combined[col], errors="coerce").fillna(med)
                else:
                    vals = combined[col].where(combined[col].notna(), "__MISSING__").astype(str)
                    cats = sorted(vals.unique())
                    mapping = {v: i for i, v in enumerate(cats)}
                    self.cat_mappings[col] = mapping
                    self.encoders[col] = {i: v for v, i in mapping.items()}
                    encoded[col] = vals.map(mapping).astype(float)
                    
            self.encoded_train = encoded.loc[self.pw.X_train.index].to_numpy(dtype=float)
            
            self.explainer = LimeTabularExplainer(
                training_data=self.encoded_train,
                feature_names=list(self.pw.X.columns),
                class_names=["Bad Credit Risk", "Good Credit Risk"],
                mode="classification",
                discretize_continuous=True,
                random_state=SEED
            )
            self._initialized = True

    def _decode_lime_array(self, arr: np.ndarray) -> pd.DataFrame:
        arr = np.asarray(arr)
        out = pd.DataFrame(index=np.arange(arr.shape[0]))
        for j, col in enumerate(self.pw.X.columns):
            if col in self.pw.numeric_cols:
                out[col] = arr[:, j]
            else:
                reverse = self.encoders[col]
                fallback = next(iter(reverse.values()))
                ids = np.rint(arr[:, j]).astype(int)
                out[col] = [reverse.get(i, fallback) for i in ids]
                out[col] = out[col].astype("object")
        return out[self.pw.X.columns]

    def _encode_instance(self, input_row: Dict[str, Any]) -> np.ndarray:
        row_encoded = []
        for col in self.pw.X.columns:
            if col in self.pw.numeric_cols:
                val = float(input_row.get(col, self.pw.X_train[col].median()))
                row_encoded.append(val)
            else:
                str_val = str(input_row.get(col, "__MISSING__"))
                mapping = self.cat_mappings.get(col, {})
                code = mapping.get(str_val, 0)
                row_encoded.append(float(code))
        return np.array(row_encoded, dtype=float)

    def explain(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_explainer()
        
        instance_vec = self._encode_instance(input_row)
        
        # Explain instance with 500 perturbation samples for interactive speed
        exp = self.explainer.explain_instance(
            instance_vec,
            lambda arr: self.pw.pipeline.predict_proba(self._decode_lime_array(arr)),
            num_features=8,
            num_samples=500,
            labels=(1,)
        )
        
        local_r2 = float(exp.score)
        rules = exp.as_list(label=1)
        
        # Fidelity metric: clamped local surrogate R²
        fidelity = max(0.0, min(1.0, local_r2))
        
        positive_rules = []
        negative_rules = []
        for rule_text, weight in rules:
            rule_entry = {
                "rule": rule_text,
                "weight": round(float(weight), 4),
                "direction": "Supports Good Risk" if weight > 0 else "Supports Bad Risk"
            }
            if weight > 0:
                positive_rules.append(rule_entry)
            else:
                negative_rules.append(rule_entry)
                
        return {
            "type": "lime",
            "title": "LIME Local Interpretable Surrogate",
            "local_r2": round(local_r2, 4),
            "fidelity": round(fidelity, 4),
            "fidelity_description": f"Local surrogate R² in neighborhood = {local_r2:.4f} (clamped fidelity = {fidelity:.4f}).",
            "local_rules": [
                {"rule": r[0], "weight": round(float(r[1]), 4), "impact": "Positive (Good)" if r[1] > 0 else "Negative (Bad)"}
                for r in rules
            ],
            "positive_rules": positive_rules,
            "negative_rules": negative_rules,
            "caveat": "LIME approximates the model locally using a linear surrogate model. Good local R² indicates good local fit within the perturbation neighborhood, but does not guarantee global fidelity."
        }
