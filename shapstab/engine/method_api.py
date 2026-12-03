"""Contract between the frozen engine and candidate methods.

A method returns *local* attributions plus a predictor. The engine computes
global importance itself (mean |phi|) and checks that the attributions add up
to the predictor's own margin, so a method cannot report a ranking that is
decoupled from the model it claims to explain.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .data import DataSplits


@dataclass
class ReplicateOutput:
    local_attr: np.ndarray                                  # (n_explain, p), margin units
    base_value: float | np.ndarray                          # scalar or (n_explain,)
    predict_proba: Callable[[pd.DataFrame], np.ndarray]     # P(y=1) = sigmoid(margin)
    info: dict | None = None


class Method(ABC):
    name: str = "abstract"
    models_per_replicate: int = 1

    def __init__(self, **params):
        self.params = params

    def spec(self) -> dict:
        return {"name": self.name, "params": self.params,
                "models_per_replicate": self.models_per_replicate}

    @abstractmethod
    def fit_explain(self, data: DataSplits, seeds: list[int]) -> ReplicateOutput:
        """Train on data.train (val may be used for early stopping/selection),
        explain data.explain. Must not touch data.test."""
