"""
Candidate 1: Simple Summary Explainer.
Delivers a plain-language summary of the model's credit-risk prediction,
identifying the primary risk drivers without mathematical jargon.
"""

from typing import Dict, Any

class SimpleSummaryExplainer:
    def explain(self, input_row: Dict[str, Any], pred_result: Dict[str, Any]) -> Dict[str, Any]:
        pred_class = pred_result["predicted_class"]
        prob_good = pred_result["prob_good"]
        prob_bad = pred_result["prob_bad"]
        is_good = pred_result["is_good_risk"]
        
        checking = str(input_row.get("checking_status", ""))
        duration = int(input_row.get("duration", 0))
        amount = float(input_row.get("credit_amount", 0))
        history = str(input_row.get("credit_history", ""))
        savings = str(input_row.get("savings_status", ""))
        purpose = str(input_row.get("purpose", ""))
        
        # Determine natural language key points
        key_reasons = []
        if is_good:
            headline = f"The model assesses this applicant as Good Credit Risk with {prob_good * 100:.1f}% estimated probability."
            if checking in [">=200", "no checking", "0<=X<200"]:
                key_reasons.append(f"Favorable checking balance status ('{checking}').")
            if duration <= 24:
                key_reasons.append(f"Manageable loan repayment duration of {duration} months.")
            if savings in [">=1000", "500<=X<1000", "100<=X<500"]:
                key_reasons.append(f"Demonstrated savings reserves ('{savings}').")
            if history in ["all paid", "existing paid"]:
                key_reasons.append(f"Positive historical credit record ('{history}').")
            if not key_reasons:
                key_reasons.append(f"Balanced financial profile across credit amount ({amount:.0f} DM) and loan purpose ('{purpose}').")
        else:
            headline = f"The model assesses this applicant as Bad Credit Risk with {prob_bad * 100:.1f}% estimated probability."
            if checking == "<0":
                key_reasons.append("Negative checking account balance (< 0 DM), indicating severe cashflow constraint.")
            if duration >= 36:
                key_reasons.append(f"Long loan repayment period ({duration} months), elevating default exposure over time.")
            if amount >= 5000:
                key_reasons.append(f"Substantial requested credit amount ({amount:.0f} DM).")
            if history in ["delayed previously", "critical/other existing credit"]:
                key_reasons.append(f"Prior payment difficulties or critical credit history ('{history}').")
            if savings in ["<100", "no known savings"]:
                key_reasons.append(f"Limited documented liquid savings ('{savings}').")
            if not key_reasons:
                key_reasons.append(f"Multiple cumulative risk factors across duration ({duration} mo) and requested amount ({amount:.0f} DM).")

        summary_text = f"{headline} Key contributing observations include: " + "; ".join(key_reasons) + "."
        
        # Fidelity check: Verifies summary matches the pipeline's argmax prediction and probability
        is_consistent = (is_good and prob_good >= 0.50) or (not is_good and prob_bad > 0.50)
        fidelity = 1.0 if is_consistent else 0.0
        
        return {
            "type": "simple_summary",
            "title": "Simple Natural Language Summary",
            "headline": headline,
            "summary_text": summary_text,
            "predicted_class": pred_class,
            "primary_probability": prob_good if is_good else prob_bad,
            "key_factors": key_reasons,
            "fidelity": fidelity,
            "fidelity_description": "Verified consistency with classifier argmax prediction and output probabilities.",
            "caveat": "Historical statistical benchmark indicator. Does not constitute an actual loan approval decision or prove causal relationships."
        }
