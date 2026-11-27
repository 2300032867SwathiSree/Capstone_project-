"""
ColabEval FastAPI Backend Server
--------------------------------
Runs inside Google Colab (exposed via Cloudflare Tunnel or ngrok) or locally
for testing (`python colab/server.py`).

Features:
- Dynamic model & dataset catalog (/catalog)
- In-memory caching of models and datasets across runs for low latency
- Streaming NDJSON evaluation endpoint (/evaluate)
- Custom Python code execution endpoint (/execute) with live stdout/stderr
  streaming and automatic matplotlib plot capture
- Two-way sync (/results): runs triggered from the website OR pushed directly
  from a Google Colab cell via `publish_result(...)` appear on the site.
"""

from __future__ import annotations

import base64
import contextlib
import gc
import importlib.util
import io
import json
import os
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Configuration & Runtime State
# ---------------------------------------------------------------------------

CONFIG: Dict[str, Any] = {
    # Set EVAL_PASSCODE in env or update CONFIG["passcode"] in Colab.
    # Leave empty ("") to disable passcode checks.
    "passcode": os.environ.get("EVAL_PASSCODE", "").strip(),
    "max_history": 100,
    "default_timeout_sec": 900,
    "max_timeout_sec": 7200,
}

MODEL_CACHE: Dict[str, Any] = {}
DATASET_CACHE: Dict[str, Any] = {}
RESULTS_HISTORY: List[Dict[str, Any]] = []
HISTORY_LOCK = threading.Lock()
KERNEL_GLOBALS: Dict[str, Any] = {"__name__": "__main__"}
KERNEL_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_runtime() -> str:
    if os.path.exists("/kaggle") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "google_colab"
    return "local"


_GPU_INFO_CACHE: Optional[Dict[str, Any]] = None


def _detect_gpu() -> Dict[str, Any]:
    global _GPU_INFO_CACHE
    if _GPU_INFO_CACHE is not None:
        return _GPU_INFO_CACHE

    # Fast nvidia-smi check avoids importing heavy PyTorch on /health pings
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                _GPU_INFO_CACHE = {
                    "available": True,
                    "name": parts[0],
                    "memory_gb": round(float(parts[1]) / 1024.0, 2),
                }
                return _GPU_INFO_CACHE
    except Exception:
        pass

    # Fallback if torch is already imported in this process
    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                _GPU_INFO_CACHE = {
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "memory_gb": round(props.total_memory / (1024**3), 2),
                }
                return _GPU_INFO_CACHE
        except Exception:
            pass

    _GPU_INFO_CACHE = {"available": False, "name": "CPU Only", "memory_gb": 0.0}
    return _GPU_INFO_CACHE


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _verify_passcode(x_passcode: Optional[str]) -> None:
    expected = CONFIG.get("passcode", "")
    if expected and (x_passcode or "").strip() != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-Passcode header. Check your Colab passcode.",
        )


def _store_result(record: Dict[str, Any]) -> Dict[str, Any]:
    with HISTORY_LOCK:
        RESULTS_HISTORY.insert(0, record)
        del RESULTS_HISTORY[CONFIG["max_history"] :]
    return record


def _ndjson(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, default=str) + "\n"


# ---------------------------------------------------------------------------
# Built-in Sample Sentiment Dataset (Works immediately with zero downloads)
# ---------------------------------------------------------------------------

SENTIMENT_SAMPLES: List[tuple[str, int]] = [
    ("This movie was an absolute masterpiece with unforgettable performances.", 1),
    ("Terrible pacing and a completely predictable ending. Waste of time.", 0),
    ("I loved every minute of it—visually stunning and deeply moving.", 1),
    ("The plot made no sense and the dialogue felt painfully robotic.", 0),
    ("Brilliant direction and a soundtrack that stays with you for days.", 1),
    ("Boring from start to finish; I almost walked out halfway through.", 0),
    ("A charming, heartfelt story that exceeded all of my expectations.", 1),
    ("Overhyped nonsense with flat characters and awful editing.", 0),
    ("Smart, witty, and genuinely entertaining from the opening scene.", 1),
    ("Disappointing sequel that ruins everything great about the original.", 0),
    ("Superb acting and tight writing make this a must-watch film.", 1),
    ("Clumsy jokes, weak visuals, and zero emotional payoff.", 0),
    ("Fast delivery, solid build quality, and works exactly as described!", 1),
    ("Stopped working after two days and customer support never replied.", 0),
    ("Best purchase I have made this year—worth every single penny.", 1),
    ("Cheap plastic feel and the battery drains in less than an hour.", 0),
    ("Setup took two minutes and performance has been rock solid.", 1),
    ("Arrived scratched, missing cables, and completely unusable.", 0),
    ("Clean interface, crisp display, and surprisingly fast for the price.", 1),
    ("Constant crashes and freezing make this software frustrating to use.", 0),
    ("Highly recommend to anyone looking for a reliable everyday tool.", 1),
    ("Do not buy this—total ripoff compared to cheaper alternatives.", 0),
    ("Thoughtful engineering and great attention to detail throughout.", 1),
    ("Confusing instructions and poor quality control ruined the experience.", 0),
]


# ---------------------------------------------------------------------------
# Catalog Definition (Add your own custom models & datasets here!)
# ---------------------------------------------------------------------------


def get_catalog() -> Dict[str, List[Dict[str, Any]]]:
    has_sklearn = _has_module("sklearn")
    has_transformers = _has_module("transformers") and _has_module("torch")

    models = [
        {
            "id": "random_forest",
            "name": "Random Forest Classifier",
            "task": "classification",
            "framework": "scikit-learn",
            "description": "100-tree ensemble classifier — strong tabular baseline.",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "logistic_regression",
            "name": "Logistic Regression",
            "task": "classification",
            "framework": "scikit-learn",
            "description": "Fast regularized linear classifier with feature scaling.",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "svm_rbf",
            "name": "Support Vector Machine (RBF)",
            "task": "classification",
            "framework": "scikit-learn",
            "description": "Kernel SVM with standardized features.",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "gradient_boosting",
            "name": "Gradient Boosting",
            "task": "classification",
            "framework": "scikit-learn",
            "description": "Sequential boosted decision trees for high tabular accuracy.",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "mlp_neural_net",
            "name": "MLP Neural Network",
            "task": "classification",
            "framework": "scikit-learn",
            "description": "2-layer feedforward neural network (64 -> 32 ReLU).",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "tfidf_logreg",
            "name": "TF-IDF + Logistic Regression",
            "task": "nlp_sentiment",
            "framework": "scikit-learn",
            "description": "Classic lightweight NLP baseline for comparing against Transformers.",
            "available": has_sklearn,
            "requires_gpu": False,
        },
        {
            "id": "distilbert_sst2",
            "name": "DistilBERT (SST-2 Sentiment)",
            "task": "nlp_sentiment",
            "framework": "huggingface",
            "description": "Pretrained Transformer (distilbert-base-uncased-finetuned-sst-2-english). Uses Colab GPU automatically.",
            "available": has_transformers,
            "requires_gpu": True,
        },
    ]

    datasets = [
        {
            "id": "iris",
            "name": "Iris Flowers",
            "task": "classification",
            "samples": 150,
            "description": "3-class species classification (4 numeric features).",
            "available": has_sklearn,
        },
        {
            "id": "wine",
            "name": "Wine Recognition",
            "task": "classification",
            "samples": 178,
            "description": "3-class wine cultivar dataset (13 chemical features).",
            "available": has_sklearn,
        },
        {
            "id": "breast_cancer",
            "name": "Breast Cancer Wisconsin",
            "task": "classification",
            "samples": 569,
            "description": "Binary diagnostic dataset (30 cell-nucleus features).",
            "available": has_sklearn,
        },
        {
            "id": "digits",
            "name": "Handwritten Digits (8x8)",
            "task": "classification",
            "samples": 1797,
            "description": "10-class optical digit recognition (64 pixel features).",
            "available": has_sklearn,
        },
        {
            "id": "sentiment_sample",
            "name": "Review Sentiment Benchmark",
            "task": "nlp_sentiment",
            "samples": len(SENTIMENT_SAMPLES),
            "description": "Balanced movie & product review sentiment benchmark (positive vs negative).",
            "available": True,
        },
    ]

    return {"models": models, "datasets": datasets}


# ---------------------------------------------------------------------------
# Dataset & Model Loaders (with In-Memory Caching)
# ---------------------------------------------------------------------------


def _load_tabular_dataset(dataset_id: str) -> tuple[Dict[str, Any], bool]:
    if dataset_id in DATASET_CACHE:
        return DATASET_CACHE[dataset_id], True

    from sklearn import datasets as sk_datasets  # type: ignore

    loaders = {
        "iris": sk_datasets.load_iris,
        "wine": sk_datasets.load_wine,
        "breast_cancer": sk_datasets.load_breast_cancer,
        "digits": sk_datasets.load_digits,
    }
    if dataset_id not in loaders:
        raise ValueError(f"Unknown tabular dataset: {dataset_id}")

    bunch = loaders[dataset_id]()
    payload = {
        "X": bunch.data,
        "y": bunch.target,
        "target_names": [str(x) for x in bunch.target_names],
    }
    DATASET_CACHE[dataset_id] = payload
    return payload, False


def _build_sklearn_model(model_id: str, seed: int) -> Any:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.neural_network import MLPClassifier  # type: ignore
    from sklearn.pipeline import make_pipeline  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore
    from sklearn.svm import SVC  # type: ignore

    if model_id == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed)
    if model_id == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    if model_id == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed))
    if model_id == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed)
    if model_id == "mlp_neural_net":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
        )
    raise ValueError(f"Unknown tabular model: {model_id}")


# ---------------------------------------------------------------------------
# Helper for Pushing Results Directly from Google Colab Cells
# ---------------------------------------------------------------------------


def publish_result(
    title: str,
    model_name: str,
    dataset_name: str,
    metrics: Dict[str, float],
    logs: str = "",
    confusion_matrix: Optional[Dict[str, Any]] = None,
    figures: Optional[List[Any]] = None,
    samples_evaluated: int = 0,
    duration_ms: int = 0,
) -> Dict[str, Any]:
    """
    Call this from ANY Google Colab cell to immediately publish an evaluation
    result (metrics, logs, and optional matplotlib Figure objects) to the website!
    """
    encoded_plots: List[str] = []
    for fig in figures or []:
        if isinstance(fig, str):
            encoded_plots.append(
                fig if fig.startswith("data:image/") else f"data:image/png;base64,{fig}"
            )
        elif hasattr(fig, "savefig"):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
            buf.seek(0)
            b64 = base64.b64encode(buf.read()).decode("ascii")
            encoded_plots.append(f"data:image/png;base64,{b64}")

    record = {
        "id": f"colab_{uuid.uuid4().hex[:8]}",
        "timestamp": _utc_now_iso(),
        "kind": "colab_push",
        "source": "colab",
        "title": title,
        "model_id": model_name.lower().replace(" ", "_"),
        "model_name": model_name,
        "dataset_id": dataset_name.lower().replace(" ", "_"),
        "dataset_name": dataset_name,
        "cached_model": False,
        "cached_dataset": False,
        "duration_ms": int(duration_ms),
        "samples_evaluated": int(samples_evaluated),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "confusion_matrix": confusion_matrix,
        "logs": logs,
        "plots": encoded_plots,
        "exit_code": 0,
    }
    return _store_result(record)


# ---------------------------------------------------------------------------
# FastAPI App & Request Schemas
# ---------------------------------------------------------------------------

app = FastAPI(title="ColabEval Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    dataset_id: str
    sample_limit: int = Field(default=500, ge=10, le=50000)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    seed: int = Field(default=42, ge=0, le=999999)


class ExecuteRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=200000)
    timeout_sec: int = Field(default=900, ge=5, le=7200)
    title: str = Field(default="Custom Python Script", max_length=120)
    persistent: bool = Field(default=True)
    env_overrides: Dict[str, str] = Field(default_factory=dict)


class PublishResultRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    title: str
    model_name: str = "Custom Model"
    dataset_name: str = "Custom Dataset"
    metrics: Dict[str, float] = Field(default_factory=dict)
    logs: str = ""
    confusion_matrix: Optional[Dict[str, Any]] = None
    plots: List[str] = Field(default_factory=list)
    samples_evaluated: int = 0
    duration_ms: int = 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "ColabEval Backend",
        "status": "online",
        "runtime": _detect_runtime(),
        "gpu": _detect_gpu(),
        "endpoints": ["/health", "/execute", "/evaluate", "/results", "/kernel/reset"],
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    user_vars = sorted(
        k
        for k in KERNEL_GLOBALS.keys()
        if not k.startswith("_") and k not in {"show_image", "publish_result"}
    )
    return {
        "status": "online",
        "runtime": _detect_runtime(),
        "gpu": _detect_gpu(),
        "python_version": platform.python_version(),
        "cached_models": sorted(MODEL_CACHE.keys()),
        "cached_datasets": sorted(DATASET_CACHE.keys()),
        "kernel_vars": user_vars[:25],
        "total_results": len(RESULTS_HISTORY),
        "passcode_required": bool(CONFIG.get("passcode")),
    }


@app.get("/catalog")
def catalog() -> Dict[str, Any]:
    return get_catalog()


@app.get("/results")
def list_results() -> Dict[str, Any]:
    with HISTORY_LOCK:
        return {"results": list(RESULTS_HISTORY)}


@app.post("/results")
def post_result(
    req: PublishResultRequest,
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> Dict[str, Any]:
    _verify_passcode(x_passcode)
    rec = publish_result(
        title=req.title,
        model_name=req.model_name,
        dataset_name=req.dataset_name,
        metrics=req.metrics,
        logs=req.logs,
        confusion_matrix=req.confusion_matrix,
        figures=req.plots,
        samples_evaluated=req.samples_evaluated,
        duration_ms=req.duration_ms,
    )
    return {"result": rec}


@app.delete("/results/{run_id}")
def delete_single_result(
    run_id: str,
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> Dict[str, Any]:
    _verify_passcode(x_passcode)
    with HISTORY_LOCK:
        before = len(RESULTS_HISTORY)
        RESULTS_HISTORY[:] = [r for r in RESULTS_HISTORY if r.get("id") != run_id]
        removed = before - len(RESULTS_HISTORY)
    return {"deleted": bool(removed), "id": run_id}


@app.delete("/results")
def clear_results(
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> Dict[str, Any]:
    _verify_passcode(x_passcode)
    with HISTORY_LOCK:
        RESULTS_HISTORY.clear()
    return {"cleared": True}


@app.post("/cache/clear")
def clear_cache(
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> Dict[str, Any]:
    _verify_passcode(x_passcode)
    MODEL_CACHE.clear()
    DATASET_CACHE.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return {"cleared": True, "cached_models": [], "cached_datasets": []}


@app.post("/kernel/reset")
def reset_kernel(
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> Dict[str, Any]:
    _verify_passcode(x_passcode)
    with KERNEL_LOCK:
        KERNEL_GLOBALS.clear()
        KERNEL_GLOBALS["__name__"] = "__main__"
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return {"reset": True, "kernel_vars": []}


@app.post("/evaluate")
def evaluate_model(
    req: EvaluateRequest,
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> StreamingResponse:
    _verify_passcode(x_passcode)

    cat = get_catalog()
    model_meta = next((m for m in cat["models"] if m["id"] == req.model_id), None)
    dataset_meta = next((d for d in cat["datasets"] if d["id"] == req.dataset_id), None)

    if not model_meta:
        raise HTTPException(status_code=400, detail=f"Unknown model_id: {req.model_id}")
    if not dataset_meta:
        raise HTTPException(status_code=400, detail=f"Unknown dataset_id: {req.dataset_id}")
    if not model_meta["available"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_meta['name']}' requires {model_meta['framework']}, which is not installed in this runtime.",
        )
    if model_meta["task"] != dataset_meta["task"]:
        raise HTTPException(
            status_code=400,
            detail=f"Task mismatch: model is '{model_meta['task']}' but dataset is '{dataset_meta['task']}'.",
        )

    def stream_eval() -> Generator[str, None, None]:
        t0 = time.perf_counter()
        log_lines: List[str] = []

        def emit_log(msg: str) -> str:
            log_lines.append(msg)
            return _ndjson({"type": "log", "message": msg, "stream": "stdout"})

        try:
            from sklearn.metrics import (  # type: ignore
                accuracy_score,
                classification_report,
                confusion_matrix,
                precision_recall_fscore_support,
            )
            from sklearn.model_selection import train_test_split  # type: ignore

            yield emit_log(
                f"[START] Evaluating {model_meta['name']} on {dataset_meta['name']} "
                f"(runtime={_detect_runtime()}, gpu={_detect_gpu()['name']})"
            )
            yield _ndjson({"type": "progress", "percent": 15, "stage": "Loading dataset"})

            # ---------------- TABULAR CLASSIFICATION ----------------
            if model_meta["task"] == "classification":
                data, cached_dataset = _load_tabular_dataset(req.dataset_id)
                X, y, labels = data["X"], data["y"], data["target_names"]
                yield emit_log(
                    f"Dataset loaded ({len(y)} rows, {X.shape[1]} features) — "
                    f"{'CACHE HIT' if cached_dataset else 'fresh load'}"
                )

                if len(y) > req.sample_limit:
                    X = X[: req.sample_limit]
                    y = y[: req.sample_limit]
                    yield emit_log(f"Applied sample limit: using first {len(y)} rows")

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=req.test_size, random_state=req.seed, stratify=y
                )
                yield emit_log(f"Split: {len(y_train)} train / {len(y_test)} test samples")
                yield _ndjson({"type": "progress", "percent": 45, "stage": "Training / Loading model"})

                cache_key = f"{req.model_id}::{req.dataset_id}::{len(y)}::{req.test_size}::{req.seed}"
                if cache_key in MODEL_CACHE:
                    model = MODEL_CACHE[cache_key]
                    cached_model = True
                    yield emit_log("Model retrieved from RAM cache (skipping re-training!)")
                else:
                    cached_model = False
                    model = _build_sklearn_model(req.model_id, req.seed)
                    t_fit = time.perf_counter()
                    model.fit(X_train, y_train)
                    fit_ms = int((time.perf_counter() - t_fit) * 1000)
                    MODEL_CACHE[cache_key] = model
                    yield emit_log(f"Model trained in {fit_ms} ms and cached in memory")

                yield _ndjson({"type": "progress", "percent": 80, "stage": "Running inference"})
                y_pred = model.predict(X_test)

            # ---------------- NLP SENTIMENT ----------------
            elif model_meta["task"] == "nlp_sentiment":
                cached_dataset = "sentiment_sample" in DATASET_CACHE
                if not cached_dataset:
                    DATASET_CACHE["sentiment_sample"] = SENTIMENT_SAMPLES
                texts = [t for t, _ in SENTIMENT_SAMPLES][: req.sample_limit]
                y_all = [lbl for _, lbl in SENTIMENT_SAMPLES][: req.sample_limit]
                labels = ["negative", "positive"]
                yield emit_log(f"Loaded {len(texts)} review samples ({'CACHE HIT' if cached_dataset else 'fresh'})")

                if req.model_id == "tfidf_logreg":
                    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
                    from sklearn.linear_model import LogisticRegression  # type: ignore
                    from sklearn.pipeline import make_pipeline  # type: ignore

                    X_train, X_test, y_train, y_test = train_test_split(
                        texts, y_all, test_size=req.test_size, random_state=req.seed, stratify=y_all
                    )
                    yield _ndjson({"type": "progress", "percent": 50, "stage": "Training TF-IDF baseline"})
                    cache_key = f"tfidf_logreg::sentiment::{req.test_size}::{req.seed}"
                    if cache_key in MODEL_CACHE:
                        pipe = MODEL_CACHE[cache_key]
                        cached_model = True
                        yield emit_log("TF-IDF pipeline loaded from cache")
                    else:
                        cached_model = False
                        pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=500))
                        pipe.fit(X_train, y_train)
                        MODEL_CACHE[cache_key] = pipe
                        yield emit_log("Trained TF-IDF + Logistic Regression baseline")
                    y_pred = pipe.predict(X_test)
                else:
                    import torch  # type: ignore
                    from transformers import pipeline as hf_pipeline  # type: ignore

                    yield _ndjson({"type": "progress", "percent": 45, "stage": "Loading Hugging Face model"})
                    cache_key = "hf::distilbert_sst2"
                    if cache_key in MODEL_CACHE:
                        clf = MODEL_CACHE[cache_key]
                        cached_model = True
                        yield emit_log("DistilBERT loaded from GPU/RAM cache (instant!)")
                    else:
                        cached_model = False
                        device = 0 if torch.cuda.is_available() else -1
                        yield emit_log(
                            f"Loading distilbert-base-uncased-finetuned-sst-2-english on "
                            f"{'GPU (cuda:0)' if device == 0 else 'CPU'}..."
                        )
                        clf = hf_pipeline(
                            "sentiment-analysis",
                            model="distilbert-base-uncased-finetuned-sst-2-english",
                            device=device,
                        )
                        MODEL_CACHE[cache_key] = clf
                        yield emit_log("Model loaded and cached in memory")

                    yield _ndjson({"type": "progress", "percent": 75, "stage": "Running Transformer inference"})
                    y_test = y_all
                    preds = clf(texts, truncation=True)
                    y_pred = [1 if p["label"].upper().startswith("POS") else 0 for p in preds]
            else:
                raise ValueError(f"Unsupported task: {model_meta['task']}")

            # ---------------- METRICS ----------------
            yield _ndjson({"type": "progress", "percent": 92, "stage": "Computing metrics"})
            acc = float(accuracy_score(y_test, y_pred))
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_test, y_pred, average="weighted", zero_division=0
            )
            cm = confusion_matrix(y_test, y_pred).tolist()
            report = classification_report(y_test, y_pred, target_names=labels, zero_division=0)

            duration_ms = int((time.perf_counter() - t0) * 1000)
            yield emit_log("\nClassification Report:\n" + report)
            yield emit_log(f"[DONE] Accuracy={acc:.4f}, F1={float(f1):.4f} in {duration_ms} ms")

            record = {
                "id": f"eval_{uuid.uuid4().hex[:8]}",
                "timestamp": _utc_now_iso(),
                "kind": "evaluation",
                "source": "website",
                "title": f"{model_meta['name']} on {dataset_meta['name']}",
                "model_id": req.model_id,
                "model_name": model_meta["name"],
                "dataset_id": req.dataset_id,
                "dataset_name": dataset_meta["name"],
                "cached_model": cached_model,
                "cached_dataset": cached_dataset,
                "duration_ms": duration_ms,
                "samples_evaluated": len(y_test),
                "metrics": {
                    "accuracy": round(acc, 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1_score": round(float(f1), 4),
                },
                "confusion_matrix": {"labels": labels, "matrix": cm},
                "logs": "\n".join(log_lines),
                "plots": [],
                "exit_code": 0,
            }
            _store_result(record)
            yield _ndjson({"type": "progress", "percent": 100, "stage": "Complete"})
            yield _ndjson({"type": "result", "data": record})

        except Exception as exc:
            tb = traceback.format_exc()
            yield _ndjson({"type": "log", "message": tb, "stream": "stderr"})
            yield _ndjson({"type": "error", "message": str(exc)})

    return StreamingResponse(stream_eval(), media_type="application/x-ndjson")


# Subprocess preamble that captures matplotlib figures and show_image() automatically
_RUNNER_PREAMBLE = r'''
import os, sys, atexit, json, base64, io
_PLOT_DIR = os.environ.get("_COLABEVAL_PLOT_DIR", "")
_PLOT_COUNT = [0]

def _save_all_figures():
    if not _PLOT_DIR:
        return
    try:
        import matplotlib.pyplot as plt
        for num in list(plt.get_fignums()):
            fig = plt.figure(num)
            _PLOT_COUNT[0] += 1
            out = os.path.join(_PLOT_DIR, f"plot_{_PLOT_COUNT[0]:03d}.png")
            fig.savefig(out, format="png", dpi=130, bbox_inches="tight")
        plt.close("all")
    except Exception:
        pass

def show_image(img, caption=""):
    if not _PLOT_DIR:
        return
    try:
        from PIL import Image
        import numpy as np
        _PLOT_COUNT[0] += 1
        out = os.path.join(_PLOT_DIR, f"plot_{_PLOT_COUNT[0]:03d}.png")
        if isinstance(img, (str, os.PathLike)):
            Image.open(img).save(out, format="PNG")
        elif hasattr(img, "save"):
            img.save(out, format="PNG")
        elif isinstance(img, np.ndarray):
            Image.fromarray(img).save(out, format="PNG")
        if caption:
            print(f"[IMAGE] {caption}")
    except Exception as e:
        print(f"[IMAGE ERROR] {e}", file=sys.stderr)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    def _patched_show(*args, **kwargs):
        _save_all_figures()
    _plt.show = _patched_show
    atexit.register(_save_all_figures)
except Exception:
    pass
'''


class _QueueTextStream(io.TextIOBase):
    """Thread-safe text stream that pushes lines live while throttling tqdm \\r progress spam."""

    def __init__(self, out_q: "queue.Queue[tuple[str, Optional[str]]]", stream_name: str):
        self._q = out_q
        self._name = stream_name
        self._buf = ""
        self._last_cr_emit = 0.0

    def write(self, s: str) -> int:
        if not s:
            return 0
        text = s.replace("\r\n", "\n")
        # Throttle carriage-return (\r) tqdm progress bars to 1 update/sec to prevent browser/tunnel flooding
        if "\r" in text and "\n" not in text:
            now = time.perf_counter()
            if now - self._last_cr_emit >= 1.0:
                latest = text.split("\r")[-1].strip()
                if latest:
                    self._last_cr_emit = now
                    self._q.put((self._name, latest))
            return len(s)

        self._buf += text.replace("\r", "\n")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._q.put((self._name, line))
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._q.put((self._name, self._buf))
            self._buf = ""


def _parse_structured_line(
    line: str,
    extracted_metrics: Dict[str, Any],
    extracted_tables: List[Dict[str, Any]],
) -> None:
    if line.startswith("METRICS_JSON:"):
        raw = line.split("METRICS_JSON:", 1)[1].strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if isinstance(v, (int, float)):
                        extracted_metrics[str(k)] = round(float(v), 4)
                    elif isinstance(v, str):
                        extracted_metrics[str(k)] = v
        except Exception:
            pass
    elif line.startswith("TABLE_JSON:"):
        raw = line.split("TABLE_JSON:", 1)[1].strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("columns"), list) and isinstance(parsed.get("rows"), list):
                extracted_tables.append(parsed)
        except Exception:
            pass


def _encode_image_to_data_uri(img: Any) -> Optional[str]:
    try:
        if isinstance(img, str) and img.startswith("data:image/"):
            return img
        buf = io.BytesIO()
        if hasattr(img, "savefig"):
            img.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        elif hasattr(img, "save"):
            img.save(buf, format="PNG")
        elif isinstance(img, (str, Path)) and Path(img).exists():
            from PIL import Image  # type: ignore

            Image.open(img).save(buf, format="PNG")
        else:
            import numpy as np  # type: ignore
            from PIL import Image  # type: ignore

            if isinstance(img, np.ndarray):
                Image.fromarray(img).save(buf, format="PNG")
            else:
                return None
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")
    except Exception:
        return None


@app.post("/execute")
def execute_code(
    req: ExecuteRequest,
    x_passcode: Optional[str] = Header(default=None, alias="X-Passcode"),
) -> StreamingResponse:
    _verify_passcode(x_passcode)
    timeout_sec = min(req.timeout_sec, CONFIG["max_timeout_sec"])

    # Apply optional runtime env overrides (e.g., HF_TOKEN from password-masked UI input)
    for k, v in (req.env_overrides or {}).items():
        if k in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} and str(v).strip():
            os.environ["HF_TOKEN"] = str(v).strip()
            os.environ["HUGGING_FACE_HUB_TOKEN"] = str(v).strip()

    def stream_persistent() -> Generator[str, None, None]:
        t0 = time.perf_counter()
        collected_logs: List[str] = []
        extracted_metrics: Dict[str, Any] = {}
        extracted_tables: List[Dict[str, Any]] = []
        plots: List[str] = []
        out_q: queue.Queue[tuple[str, Optional[str]]] = queue.Queue()
        result_box: Dict[str, Any] = {"exit_code": 0}

        stdout_stream = _QueueTextStream(out_q, "stdout")
        stderr_stream = _QueueTextStream(out_q, "stderr")

        def _capture_open_mpl_figs() -> None:
            try:
                import matplotlib.pyplot as plt  # type: ignore

                for num in list(plt.get_fignums()):
                    uri = _encode_image_to_data_uri(plt.figure(num))
                    if uri:
                        plots.append(uri)
                plt.close("all")
            except Exception:
                pass

        def _kernel_show_image(img: Any, caption: str = "") -> None:
            uri = _encode_image_to_data_uri(img)
            if uri:
                plots.append(uri)
                if caption:
                    stdout_stream.write(f"[IMAGE] {caption}\n")
            else:
                stderr_stream.write("[IMAGE ERROR] Unsupported image object for show_image().\n")

        def worker() -> None:
            with KERNEL_LOCK:
                orig_show = None
                plt_mod = None
                try:
                    import matplotlib  # type: ignore

                    matplotlib.use("Agg", force=False)
                    import matplotlib.pyplot as _plt  # type: ignore

                    plt_mod = _plt
                    orig_show = _plt.show
                    _plt.show = lambda *a, **kw: _capture_open_mpl_figs()
                except Exception:
                    pass

                KERNEL_GLOBALS["show_image"] = _kernel_show_image
                KERNEL_GLOBALS["publish_result"] = publish_result

                try:
                    compiled = compile(req.code, "<web-editor>", "exec")
                    with contextlib.redirect_stdout(stdout_stream), contextlib.redirect_stderr(stderr_stream):
                        exec(compiled, KERNEL_GLOBALS)
                    _capture_open_mpl_figs()
                except Exception:
                    result_box["exit_code"] = 1
                    stderr_stream.write(traceback.format_exc())
                finally:
                    if plt_mod is not None and orig_show is not None:
                        plt_mod.show = orig_show
                    stdout_stream.flush()
                    stderr_stream.flush()
                    out_q.put(("done", None))

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        last_emit = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed > timeout_sec:
                msg = (
                    f"[TIMEOUT] Persistent kernel run exceeded {timeout_sec}s wait window. "
                    "Use 'Reset GPU Kernel' if execution is stuck."
                )
                collected_logs.append(msg)
                yield _ndjson({"type": "log", "message": msg, "stream": "stderr"})
                result_box["exit_code"] = 124
                break

            try:
                stream_name, line = out_q.get(timeout=0.2)
            except queue.Empty:
                if time.perf_counter() - last_emit > 12:
                    last_emit = time.perf_counter()
                    yield _ndjson({"type": "heartbeat", "elapsed_s": int(elapsed)})
                continue

            if stream_name == "done":
                break

            assert line is not None
            last_emit = time.perf_counter()
            collected_logs.append(line)
            _parse_structured_line(line, extracted_metrics, extracted_tables)
            yield _ndjson({"type": "log", "message": line, "stream": stream_name})

        duration_ms = int((time.perf_counter() - t0) * 1000)
        record = {
            "id": f"code_{uuid.uuid4().hex[:8]}",
            "timestamp": _utc_now_iso(),
            "kind": "code",
            "source": "website",
            "mode": "persistent_kernel",
            "title": req.title or "Custom Python Script",
            "model_id": "custom_code",
            "model_name": "Colab Persistent Kernel",
            "dataset_id": "custom",
            "dataset_name": "Custom / Inline",
            "cached_model": False,
            "cached_dataset": False,
            "duration_ms": duration_ms,
            "samples_evaluated": 0,
            "metrics": extracted_metrics,
            "tables": extracted_tables,
            "confusion_matrix": None,
            "logs": "\n".join(collected_logs),
            "plots": plots,
            "exit_code": result_box["exit_code"],
        }
        _store_result(record)
        yield _ndjson({"type": "result", "data": record})

    def stream_subprocess() -> Generator[str, None, None]:
        t0 = time.perf_counter()
        collected_logs: List[str] = []
        extracted_metrics: Dict[str, Any] = {}
        extracted_tables: List[Dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="colabeval_") as tmpdir:
            tmp_path = Path(tmpdir)
            plot_dir = tmp_path / "plots"
            plot_dir.mkdir()
            script_path = tmp_path / "user_script.py"
            wrapper_path = tmp_path / "runner.py"

            script_path.write_text(req.code, encoding="utf-8")
            wrapper_code = (
                _RUNNER_PREAMBLE
                + f"\nimport runpy\nrunpy.run_path({str(script_path)!r}, init_globals={{'show_image': show_image}}, run_name='__main__')\n"
            )
            wrapper_path.write_text(wrapper_code, encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["MPLBACKEND"] = "Agg"
            env["_COLABEVAL_PLOT_DIR"] = str(plot_dir)

            proc = subprocess.Popen(
                [sys.executable, "-u", str(wrapper_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            out_q: queue.Queue[tuple[str, Optional[str]]] = queue.Queue()

            def reader(pipe: Any, stream_name: str) -> None:
                try:
                    for line in iter(pipe.readline, ""):
                        out_q.put((stream_name, line.rstrip("\r\n")))
                finally:
                    pipe.close()
                    out_q.put((stream_name, None))

            t_out = threading.Thread(target=reader, args=(proc.stdout, "stdout"), daemon=True)
            t_err = threading.Thread(target=reader, args=(proc.stderr, "stderr"), daemon=True)
            t_out.start()
            t_err.start()

            closed_streams = 0
            timed_out = False
            last_emit = time.perf_counter()

            while closed_streams < 2:
                elapsed = time.perf_counter() - t0
                if elapsed > timeout_sec and not timed_out:
                    timed_out = True
                    proc.kill()
                    msg = f"[TIMEOUT] Execution exceeded {timeout_sec}s limit and was terminated."
                    collected_logs.append(msg)
                    yield _ndjson({"type": "log", "message": msg, "stream": "stderr"})
                    break

                try:
                    stream_name, line = out_q.get(timeout=0.15)
                except queue.Empty:
                    if time.perf_counter() - last_emit > 12:
                        last_emit = time.perf_counter()
                        yield _ndjson({"type": "heartbeat", "elapsed_s": int(elapsed)})
                    continue

                if line is None:
                    closed_streams += 1
                    continue

                last_emit = time.perf_counter()
                collected_logs.append(line)
                _parse_structured_line(line, extracted_metrics, extracted_tables)
                yield _ndjson({"type": "log", "message": line, "stream": stream_name})

            exit_code = proc.wait(timeout=5) if not timed_out else 124
            duration_ms = int((time.perf_counter() - t0) * 1000)

            plots: List[str] = []
            for img_file in sorted(plot_dir.glob("*.png")):
                b64 = base64.b64encode(img_file.read_bytes()).decode("ascii")
                plots.append(f"data:image/png;base64,{b64}")

            record = {
                "id": f"code_{uuid.uuid4().hex[:8]}",
                "timestamp": _utc_now_iso(),
                "kind": "code",
                "source": "website",
                "mode": "subprocess",
                "title": req.title or "Custom Python Script",
                "model_id": "custom_code",
                "model_name": "Isolated Subprocess",
                "dataset_id": "custom",
                "dataset_name": "Custom / Inline",
                "cached_model": False,
                "cached_dataset": False,
                "duration_ms": duration_ms,
                "samples_evaluated": 0,
                "metrics": extracted_metrics,
                "tables": extracted_tables,
                "confusion_matrix": None,
                "logs": "\n".join(collected_logs),
                "plots": plots,
                "exit_code": exit_code,
            }
            _store_result(record)
            yield _ndjson({"type": "result", "data": record})

    gen = stream_persistent() if req.persistent else stream_subprocess()
    return StreamingResponse(
        gen,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Local CLI Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting ColabEval server locally on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
