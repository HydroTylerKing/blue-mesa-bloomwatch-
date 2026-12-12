"""Chlorophyll a from Sentinel-2 with a random forest, after King et al. (2025).

King, T.V., Bean, R., Walton-Day, K., Mast, M.A., Gohring, E.J., Gidley, R.G.,
Day, N.K., and Gibney, N., 2025, Remote sensing of chlorophyll a and temperature
to support algal bloom monitoring in Blue Mesa Reservoir, Colorado: JAWRA 61(4),
e70038. Training data: USGS data release https://doi.org/10.5066/P9XULQAS.

Predictors are the nine visible/red-edge/NIR band reflectances and the 16
spectral indices listed in that release (formulas recovered from its training
table; a random forest is insensitive to the linear scaling between our forms
and the published ones). The target is ln(chl a, µg/L) to tame its skew.
"""

from __future__ import annotations

import json
import os

import numpy as np

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A"]
WL = {"B04": 665, "B05": 705, "B06": 740}

INDICES = {
    "Be162sub_Beck_2017": lambda b: b["B06"] - b["B04"],
    "BR23_OReilly_1998": lambda b: b["B02"] / b["B03"],
    "BR54_Gons_2002": lambda b: b["B05"] / b["B04"],
    "BR8a4_Tebb_2013": lambda b: b["B8A"] / b["B04"],
    "Go04MCI_Gower_2004": lambda b: b["B05"] - b["B06"],
    "KIVU_Beck_2016": lambda b: (b["B02"] - b["B04"]) / b["B03"],
    "MCI_Le_2013": lambda b: b["B05"] - (b["B04"] + (b["B06"] - b["B04"]) * (705 - 665) / (740 - 665)),
    "NDCI_Beck_2016": lambda b: (b["B8A"] - b["B04"]) / (b["B8A"] + b["B04"]),
    "Moses3b_Moses_2012": lambda b: (1 / b["B04"] - 1 / b["B05"]) * b["B06"],
    "NDCI_Mishra_2012": lambda b: (b["B05"] - b["B04"]) / (b["B05"] + b["B04"]),
    "S23BDA_Beck_2016": lambda b: (1 / b["B04"] - 1 / b["B05"]) * b["B8A"],
    "S2FLHBlue_Beck_2016": lambda b: b["B03"] - b["B02"],
    "S2FLHviolet_Beck_2016": lambda b: b["B03"] - b["B01"],
    "SABI_Beck_2016": lambda b: (b["B8A"] - b["B04"]) / (b["B02"] + b["B03"]),
    "Toming_2016": lambda b: b["B05"] - 0.5 * (b["B04"] + b["B06"]),
    "ZhFLH_Zhao_2010": lambda b: b["B8A"] - b["B04"],
}
FEATURES = BANDS + list(INDICES)


def features(bands: dict) -> np.ndarray:
    """Stack features along the last axis. `bands` maps band name -> reflectance array."""
    with np.errstate(divide="ignore", invalid="ignore"):
        cols = [np.asarray(bands[b], dtype=np.float32) for b in BANDS]
        cols += [np.asarray(f(bands), dtype=np.float32) for f in INDICES.values()]
    return np.stack(cols, axis=-1)


class ChlModel:
    def __init__(self, rf=None, meta=None):
        self.rf = rf
        self.meta = meta or {}

    @classmethod
    def train(cls, X, chl, n_estimators=500, seed=0, **meta):
        from sklearn.ensemble import RandomForestRegressor
        ok = np.all(np.isfinite(X), axis=1) & (chl > 0)
        rf = RandomForestRegressor(n_estimators=n_estimators, max_features=1 / 3, min_samples_leaf=1,
                                   oob_score=True, random_state=seed, n_jobs=-1)
        rf.fit(X[ok], np.log(chl[ok]))
        meta.update(n_train=int(ok.sum()), oob_r2_ln=round(float(rf.oob_score_), 3), features=FEATURES)
        return cls(rf, meta)

    def predict(self, X):
        """chl a (µg/L) for feature rows; NaN where any feature is missing."""
        shape = X.shape[:-1]
        flat = X.reshape(-1, X.shape[-1])
        ok = np.all(np.isfinite(flat), axis=1)
        out = np.full(flat.shape[0], np.nan, np.float32)
        if ok.any():
            out[ok] = np.exp(self.rf.predict(flat[ok]))
        return out.reshape(shape)

    def save(self, path):
        import joblib
        joblib.dump({"rf": self.rf, "meta": self.meta}, path, compress=3)
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump(self.meta, f, indent=1)

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["rf"], d["meta"])
