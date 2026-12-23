"""Tool 2: predict_equipment_risk (air-compressor bearing-fault classifier, advisory only)."""
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

ART = Path("ml/artifacts")
LIMITS = ["Trained on 1000 rows of one public air-compressor dataset (origin not verified as real or simulated).",
          "Held-out contiguous-block F1 was well below shuffled-split F1; do not trust it on other machines.",
          "Advisory only: a human engineer decides on any inspection or shutdown."]


class RiskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment_id: str = Field(min_length=1, max_length=60)
    sensor_features: dict[str, float]


class RiskOutput(BaseModel):
    equipment_id: str
    predicted_class: Literal["bearing_fault_suspected", "no_fault_suspected"]
    fault_probability: float = Field(ge=0, le=1)
    model_version: str
    top_factors: list[str]
    warnings: list[str]
    limitations: list[str]


def predict_equipment_risk(inp: RiskInput, art_dir: Path = ART) -> RiskOutput:
    info = json.loads((art_dir / "feature_info.json").read_text(encoding="utf-8"))
    model = joblib.load(art_dir / "bearing_lr.joblib")
    feats = info["features"]
    missing, unknown = sorted(set(feats) - set(inp.sensor_features)), sorted(set(inp.sensor_features) - set(feats))
    if missing or unknown:
        raise ValueError(f"missing features: {missing}; unknown features: {unknown}")
    x_df = pd.DataFrame([[inp.sensor_features[f] for f in feats]], columns=feats)
    if not np.isfinite(x_df.to_numpy()).all():
        raise ValueError("sensor values must be finite numbers")
    prob = float(model.predict_proba(x_df)[0, 1])
    z = model.steps[0][1].transform(x_df)[0] * model.steps[-1][1].coef_[0]
    top = [f"{feats[i]} (pushes {'up' if z[i] > 0 else 'down'}; association, not cause)" for i in np.argsort(-np.abs(z))[:3]]
    warn = [f"{f}={inp.sensor_features[f]:.3g} outside training range {info['ranges'][f]}" for f in feats
            if not info["ranges"][f][0] <= inp.sensor_features[f] <= info["ranges"][f][1]]
    return RiskOutput(equipment_id=inp.equipment_id, predicted_class="bearing_fault_suspected" if prob >= 0.5 else "no_fault_suspected",
                      fault_probability=round(prob, 4), model_version=info["version"], top_factors=top, warnings=warn, limitations=LIMITS)
