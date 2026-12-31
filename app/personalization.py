"""
Feedback-Based Personalization Engine.
Updates persistent user preferences according to the four feedback actions:
Useful, Not Useful, Skip, and Explain Differently.
Guarantees that preference changes directly affect subsequent ADAPTIVE selections
without retraining the underlying Random Forest model.
"""

from typing import Dict, Any, Optional
from app.config import FEEDBACK_ALPHA, FEEDBACK_DAMPING, CANDIDATE_SPECS
from app.db import (
    get_user_preferences, update_user_preference, record_feedback,
    get_feedback_history, reset_user_preferences
)

class PersonalizationEngine:
    def process_feedback(
        self,
        request_id: str,
        user_id: str,
        candidate_type: str,
        action: str
    ) -> Dict[str, Any]:
        """
        Processes feedback action:
        - 'Useful': Positive utility (+alpha to preference)
        - 'Not Useful': Negative utility (-alpha to preference)
        - 'Skip': Neutral disengagement (no preference penalty)
        - 'Explain Differently': Alternative request (-damping to preference)
        """
        current_prefs = get_user_preferences(user_id)
        prior_pref = float(current_prefs.get(candidate_type, 0.50))
        action_clean = action.strip()
        
        if action_clean == "Useful":
            delta = FEEDBACK_ALPHA
            new_pref = min(1.0, prior_pref + delta)
            msg = f"Positive feedback recorded for '{CANDIDATE_SPECS[candidate_type]['name']}'. Preference increased by +{delta:.2f} to {new_pref:.2f}."
        elif action_clean == "Not Useful":
            delta = -FEEDBACK_ALPHA
            new_pref = max(0.0, prior_pref + delta)
            msg = f"Negative feedback recorded for '{CANDIDATE_SPECS[candidate_type]['name']}'. Preference reduced by {delta:.2f} to {new_pref:.2f}."
        elif action_clean == "Skip":
            delta = 0.0
            new_pref = prior_pref
            msg = f"Skip recorded as neutral disengagement for '{CANDIDATE_SPECS[candidate_type]['name']}'. Preference unchanged at {new_pref:.2f}."
        elif action_clean == "Explain Differently":
            delta = -FEEDBACK_DAMPING
            new_pref = max(0.0, prior_pref + delta)
            msg = f"Alternative explanation requested. Preference for '{CANDIDATE_SPECS[candidate_type]['name']}' adjusted by {delta:.2f} to encourage variety in future adaptive selection."
        else:
            raise ValueError(f"Invalid feedback action '{action}'. Supported actions: Useful, Not Useful, Skip, Explain Differently.")

        # Persist updated preference
        updated_pref = update_user_preference(user_id, candidate_type, new_pref)
        
        # Record feedback transaction in SQLite
        fb_id = record_feedback(
            request_id=request_id,
            user_id=user_id,
            candidate_type=candidate_type,
            action=action_clean,
            prior_pref=prior_pref,
            updated_pref=updated_pref
        )
        
        refreshed_prefs = get_user_preferences(user_id)
        
        return {
            "feedback_id": fb_id,
            "request_id": request_id,
            "user_id": user_id,
            "candidate_type": candidate_type,
            "candidate_name": CANDIDATE_SPECS[candidate_type]["name"],
            "action": action_clean,
            "prior_preference": round(prior_pref, 4),
            "updated_preference": round(updated_pref, 4),
            "delta": round(delta, 4),
            "message": msg,
            "current_preferences": refreshed_prefs
        }

    def get_history(self, user_id: Optional[str] = None, limit: int = 50):
        return get_feedback_history(user_id, limit)

    def reset_preferences(self, user_id: str = "default_user"):
        return reset_user_preferences(user_id)

personalization_singleton = PersonalizationEngine()
