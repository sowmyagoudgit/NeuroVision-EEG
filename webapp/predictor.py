"""Inference wrapper around models/best_model — same preprocessing as code/02_Best_Model_Prediction.ipynb."""
import io
import json
import os
import threading

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BEST_DIR = os.path.join(ROOT, "models", "best_model")
EVAL_FILE = os.path.join(ROOT, "models", "model_evaluation_results", "all_results.json")
SAMPLE_FILE = os.path.join(ROOT, "data", "processed", "sample_inputs.npz")
OCCIPITAL = {"E70 (≈O1)": 69, "E75 (≈Oz)": 74, "E83 (≈O2)": 82}


class EEGPredictor:
    """Loads the saved best model + scaler once (lazily) and predicts single EEG trials."""

    def __init__(self):
        self.meta = json.load(open(os.path.join(BEST_DIR, "best_model_metadata.json")))
        self.class_names = self.meta["class_names"]
        self.n_elec = self.meta["n_electrodes"]
        self.n_time = self.meta["n_time_samples"]
        self.arch = self.meta["architecture"]
        self._model = self._scaler = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import joblib
                import keras
                self._scaler = joblib.load(os.path.join(BEST_DIR, "eeg_standard_scaler.joblib"))
                self._model = keras.models.load_model(os.path.join(BEST_DIR, "best_model.keras"))

    # ---- input handling -------------------------------------------------
    def parse_file(self, filename, raw_bytes):
        name = filename.lower()
        if name.endswith(".npy"):
            arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        elif name.endswith(".csv"):
            arr = np.loadtxt(io.StringIO(raw_bytes.decode("utf-8", errors="strict")), delimiter=",", ndmin=2)
            if arr.shape[0] == 1:
                arr = arr.ravel()
        else:
            raise ValueError("Only .csv or .npy files are accepted.")
        return self.validate(arr)

    def validate(self, trial):
        x = np.asarray(trial, dtype=np.float32)
        if x.ndim == 1:  # flat Stanford X_2D row, electrode-major
            if x.size < self.n_elec * self.n_time:
                raise ValueError(f"A flat row needs at least {self.n_elec * self.n_time} values; got {x.size}.")
            x = x[: (x.size // self.n_time) * self.n_time].reshape(-1, self.n_time)
        if x.ndim != 2 or x.shape[1] != self.n_time or x.shape[0] < self.n_elec:
            raise ValueError(f"Expected an array of shape (≥{self.n_elec} electrodes, {self.n_time} samples); got {x.shape}.")
        if not np.isfinite(x).all():
            raise ValueError("Input contains NaN or infinite values.")
        return x[: self.n_elec]

    # ---- prediction -----------------------------------------------------
    def predict(self, trial):
        self._load()
        x = self.validate(trial)
        z = self._scaler.transform(x.T).T.astype(np.float32)
        inp = z[None, ..., None] if self.arch in ("CNN", "CNN_LSTM") else z.T[None]
        p = self._model.predict(inp, verbose=0)[0]
        k = int(p.argmax())
        t_ms = (np.arange(self.n_time) / self.meta["sampling_rate_hz"] * 1000).round(1).tolist()
        return {
            "category": self.class_names[k], "class_id": k, "confidence": float(p[k]),
            "probabilities": {c: float(v) for c, v in zip(self.class_names, p)},
            "erp": {"time_ms": t_ms, "channels": {lab: x[ch].round(4).tolist() for lab, ch in OCCIPITAL.items()}},
        }

    # ---- project data ---------------------------------------------------
    def samples(self):
        s = np.load(SAMPLE_FILE)
        return [{"index": i, "subject": str(s["subject"][i]), "image": int(s["exemplar"][i]),
                 "true_label": self.class_names[int(s["y_true"][i])]} for i in range(len(s["y_true"]))], s["X_raw"]

    @staticmethod
    def evaluation():
        return json.load(open(EVAL_FILE))
