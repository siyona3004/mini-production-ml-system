"""Pydantic input/output contracts for the scoring API."""
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

V_COLS = [f"V{i}" for i in range(1, 29)]
MAX_MISSING = 5  # more missing PCA features than this -> reject the request


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown fields are rejected
    transaction_id: str = Field(min_length=1, max_length=64)
    Amount: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)

    @model_validator(mode="after")
    def too_many_missing(self):
        missing = [c for c in V_COLS if getattr(self, c) is None]
        if len(missing) > MAX_MISSING:
            raise ValueError(f"{len(missing)} V-features missing; at most {MAX_MISSING} allowed")
        return self


# V1..V28 are optional (a missing value is median-imputed by the fitted preprocessor)
PredictionRequest = create_model(
    "PredictionRequest",
    __base__=_TransactionBase,
    **{c: (float | None, Field(default=None, allow_inf_nan=False)) for c in V_COLS},
)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_used: str  # "lightgbm" or "logreg_fallback"
    latency_ms: float