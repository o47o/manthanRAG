"""One model calculation at a time (24 Nov 2026).

On Windows CPU, two torch calculations running at once in the engine process (embedding a query while the
reranker scores another search's passages) crashed the whole engine (APPCRASH c10.dll 0xc0000005 during
the stage 7 measurement, three searches side by side). Every embedding / reranker call now takes this
lock, so concurrent searches queue for the model instead. Database lookups and everything else still run
side by side. Each call already uses several CPU cores, so the queue costs little.

MODEL_SERIALIZE=false turns it off (the lock becomes a no-op).
"""
import contextlib
import os
import threading

_LOCK = threading.RLock()


def model_guard():
    if (os.getenv("MODEL_SERIALIZE", "true") or "true").strip().lower() in ("0", "false", "no", "off"):
        return contextlib.nullcontext()
    return _LOCK
