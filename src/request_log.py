"""Request logging for the PromptGuard API (placeholder until package D is done).

The API (app/api.py) calls log_request() once per successful /predict request. Package D fills in
this function (e.g. write to a file or MLflow); the API does not need to change for that.

Privacy: the prompt text is NEVER passed to this function. Only the result of the check is logged.
"""

from __future__ import annotations


def log_request(decision: str, confidence: float, latency_ms: float, prompt_chars: int,
                model_version: str | None) -> None:
    """Log one /predict request. Placeholder: does nothing yet (package D).

    decision       "allow" | "warn" | "block"
    confidence     probability of this decision (0..1)
    latency_ms     model time for this prompt in milliseconds
    prompt_chars   length of the prompt in characters (not the text itself)
    model_version  model version that made the decision (see GET /health)
    """
    return None
