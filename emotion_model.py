"""
emotion_model.py  -  loads the model trained by train_emotion.py and predicts emotions.

Pipeline for every sentence:
    text -> preprocess (nlp_utils) -> word ids -> pre-padding -> BiLSTM -> SOFTMAX
Softmax returns one probability per emotion (all 16 add up to 1).
"""
import os
import json
import threading

import numpy as np

from nlp_utils import preprocess

BASE = os.path.dirname(os.path.abspath(__file__))
_lock = threading.Lock()
_state = {"model": None, "idx": None, "cfg": None, "failed": False}


def _load():
    """Load model + vocabulary once (called with the lock held)."""
    if _state["model"] is not None or _state["failed"]:
        return
    try:
        import tensorflow as tf
        _state["model"] = tf.keras.models.load_model(os.path.join(BASE, "emotion_model.keras"))
        with open(os.path.join(BASE, "word_index.json")) as f:
            _state["idx"] = json.load(f)
        with open(os.path.join(BASE, "emotion_config.json")) as f:
            _state["cfg"] = json.load(f)
        print("[emotion_model] loaded, emotions:", len(_state["cfg"]["labels"]))
    except Exception as e:
        print("[emotion_model] could not load the trained model:", e)
        _state["failed"] = True


def is_ready():
    with _lock:
        _load()
        return _state["model"] is not None


def predict_many(texts, top=3):
    """Return, for each text, a list of (emotion, probability) sorted high to low.
    Returns None if the trained model is not available."""
    with _lock:
        _load()
        if _state["model"] is None:
            return None
        cfg, idx = _state["cfg"], _state["idx"]
        max_len, labels = cfg["max_len"], cfg["labels"]
        X = np.zeros((len(texts), max_len), dtype="int32")
        for r, t in enumerate(texts):
            ids = [idx.get(w, 1) for w in preprocess(t)][:max_len]
            if ids:
                X[r, max_len - len(ids):] = ids       # same pre-padding as training
        probs = _state["model"].predict(X, verbose=0)  # softmax output
    out = []
    for p in probs:
        order = p.argsort()[::-1][:top]
        out.append([(labels[i], float(p[i])) for i in order])
    return out