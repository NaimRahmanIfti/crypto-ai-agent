from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

from engine import model, pipeline


def test_cache_distinguishes_revisions_estimator_and_config(monkeypatch):
    x = pd.DataFrame({"feature": [1., 2., 3.]})
    y = x.feature.copy()
    cfg = model.ModelConfig()
    def key(config=cfg):
        return pipeline._model_cache_key("BTC", "crypto", "4h", 1, x, x, y, config)
    monkeypatch.setattr(model,"lgb",None)
    original = key()
    assert original != key(replace(cfg,seed=73))
    monkeypatch.setattr(model,"lgb", SimpleNamespace(__version__="test"))
    assert original != key()
    active = key()
    x.iloc[0,0] = 9.
    assert active != key()


def test_exact_horizon_purge_and_training_length(monkeypatch):
    index = pd.RangeIndex(27)
    x = pd.DataFrame({"x":index})
    y = pd.Series(np.sin(index))
    seen = []
    class Recorder:
        def __init__(self,cfg):
            self.cfg=cfg
        def fit(self, features, target):
            self.train = features.index
            return self
        def predict_proba(self, features):
            seen.append((self.train[0],len(self.train),self.train[-1],features.index[0]))
            return np.full(len(features),.51)
    monkeypatch.setattr(model,'DirectionModel',Recorder)
    monkeypatch.setattr(model,'classification_metrics',lambda *args: {})
    model.walk_forward(x,y,model.ModelConfig(min_train=10,max_train=10,horizon=3,step=5))
    assert sorted(seen) == [(0,10,9,13),(5,10,14,18),(10,10,19,23)]
