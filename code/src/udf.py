"""Models wrapped as DuckDB UDFs that count their calls and the time spent inside them.

EXPLAIN shows no UDF costs, so these counters are how we see what the engine actually did.
"""

import threading
import time

import duckdb

from src.models import predict_large, predict_small, sync


class ModelUDF:
    """A native (one row per call) sentiment UDF for the 'small' or 'large' model."""

    def __init__(self, model: str):
        if model not in ("small", "large"):
            raise ValueError(f"unknown model {model!r}")
        self.model = model
        self.calls = 0
        self.model_s = 0.0
        self._lock = threading.Lock()  # DuckDB may call the UDF from several threads

    def predict(self, text: str) -> str:
        t0 = time.perf_counter()
        if self.model == "small":
            label = predict_small([text])[0][0]
        else:
            label = predict_large([text])[0]
        sync()
        elapsed = time.perf_counter() - t0
        with self._lock:
            self.calls += 1
            self.model_s += elapsed
        return label

    def warm_up(self) -> None:
        """Load the model and GPU kernels once, outside any timed region."""
        self.predict("warm-up")
        self.reset()

    def reset(self) -> None:
        self.calls, self.model_s = 0, 0.0

    def register(self, con: duckdb.DuckDBPyConnection, name: str = "sentiment") -> None:
        con.create_function(name, self.predict, ["VARCHAR"], "VARCHAR")
