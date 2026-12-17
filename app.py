"""bisontontos-ml: servicio de embeddings ONNX Runtime para Bisontontos.

Por defecto usa CPUExecutionProvider con un modelo cuantizado int8
(intfloat/multilingual-e5-base, 768 dims, ~278 MB de pesos, <1 GB de RAM).
También soporta aceleración por OpenVINO al estilo de xoconoch/absmouth:

  PRIMARY_PROVIDER=OpenVINOExecutionProvider
  PRIMARY_PROVIDER_OPTIONS={"device_type":"GPU","precision":"FP32","cache_dir":"/root/.cache/onnx-openvino"}

Contrato:
  GET  /health -> {"status":"ok","model":"...","dim":N,"provider":"..."}
  POST /embed  {"texts":["..."],"input_type":"passage"|"query"}
               -> {"embeddings":[[...]],"model":"...","dim":N}
Si ML_API_KEY está definido, exige Authorization: Bearer <ML_API_KEY>.
"""
import ctypes
import gc
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
import onnxruntime as ort

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
MODEL_REPO = os.getenv("ONNX_MODEL_REPO", "Xenova/multilingual-e5-base")
MODEL_FILE = os.getenv("ONNX_MODEL_FILE", "onnx/model_quantized.onnx")
MODEL_DIR = os.getenv("ONNX_MODEL_DIR", "").strip()
MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "").strip()
API_KEY = os.getenv("ML_API_KEY", "").strip()
MAX_TEXTS = int(os.getenv("MAX_TEXTS", "256"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
INTRA_THREADS = int(os.getenv("ONNX_INTRA_OP_THREADS", str(min(4, os.cpu_count() or 1))))

# Proveedores (mismos nombres y opciones que absmouth).
PRIMARY_PROVIDER = os.getenv("PRIMARY_PROVIDER", "CPUExecutionProvider").strip()
PRIMARY_PROVIDER_OPTIONS_RAW = os.getenv("PRIMARY_PROVIDER_OPTIONS", "").strip()
CPU_PROVIDER = os.getenv("CPU_PROVIDER", "CPUExecutionProvider").strip()
CPU_PROVIDER_OPTIONS_RAW = os.getenv("CPU_PROVIDER_OPTIONS", "").strip()
CPU_FALLBACK_TTL = int(os.getenv("CPU_FALLBACK_TTL", "300"))
OV_CACHE_DIR = os.getenv("OPENVINO_CACHE_DIR", "/root/.cache/onnx-openvino")

app = FastAPI(title="bisontontos-ml")

_tokenizer: Optional[Tokenizer] = None
_model_file: str = ""
_config_file: str = ""
_input_names: List[str] = []
_output_names: List[str] = []
_dim: int = 0

_primary_session = None
_primary_provider = ""
_cpu_session = None
_cpu_last_used = 0.0


def log(msg: str) -> None:
    print(f"[bisontontos-ml] {msg}", flush=True)


def trim_memory() -> None:
    """Devuelve al SO memoria transitoria de la carga de tokenizer/modelo."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def resolve_model_paths() -> tuple[str, str, str]:
    """Devuelve (model.onnx, tokenizer.json, config.json)."""
    if MODEL_PATH:
        model = MODEL_PATH
        base = Path(model).parent
        return model, str(base / "tokenizer.json"), str(base / "config.json")
    if MODEL_DIR:
        base = Path(MODEL_DIR)
        candidates = [
            base / "model_quantized.onnx",
            base / "model_fp16.onnx",
            base / "model.onnx",
            base / "onnx" / "model_quantized.onnx",
            base / "onnx" / "model.onnx",
        ]
        model = next((str(c) for c in candidates if c.exists()), str(candidates[0]))
        return model, str(base / "tokenizer.json"), str(base / "config.json")
    model = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    tok = hf_hub_download(repo_id=MODEL_REPO, filename="tokenizer.json")
    try:
        cfg = hf_hub_download(repo_id=MODEL_REPO, filename="config.json")
    except Exception:
        cfg = ""
    return model, tok, cfg


def provider_options(name: str, raw: str, default_device: str) -> dict:
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            log(f"opciones de proveedor ignoradas (no es objeto JSON): {raw}")
        except Exception as exc:
            log(f"error parseando opciones de proveedor: {exc}")
    if name == "OpenVINOExecutionProvider":
        os.makedirs(OV_CACHE_DIR, exist_ok=True)
        return {"device_type": default_device, "precision": "FP32", "cache_dir": OV_CACHE_DIR}
    if name == "CUDAExecutionProvider":
        return {"device_id": 0}
    return {}


def new_session(provider: str, options: dict | None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, INTRA_THREADS)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Mantiene bajo el RSS en CPU; OpenVINO gestiona su propia memoria.
    if provider == "CPUExecutionProvider":
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
    providers = [provider]
    provider_options = [options] if options else None
    return ort.InferenceSession(_model_file, sess_options=opts, providers=providers, provider_options=provider_options)


def _load_tokenizer(tokenizer_path: str) -> Tokenizer:
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<s>")
    if pad_id is None:
        pad_id = 0
    tokenizer.enable_padding(pad_id=pad_id, pad_token=tokenizer.id_to_token(pad_id) or "<pad>")
    return tokenizer


def _detect_dim(session) -> int:
    for o in session.get_outputs():
        if o.shape and isinstance(o.shape[-1], int) and o.shape[-1] > 0:
            return int(o.shape[-1])
    if _config_file and Path(_config_file).exists():
        with open(_config_file, "r", encoding="utf-8") as fh:
            return int(json.load(fh).get("hidden_size", 0))
    return 0


def _ensure_cpu_session():
    global _cpu_session, _cpu_last_used
    _cpu_last_used = time.time()
    if _cpu_session is not None:
        return _cpu_session
    if CPU_PROVIDER == _primary_provider and _primary_session is not None:
        _cpu_session = _primary_session
        return _cpu_session
    options = provider_options(CPU_PROVIDER, CPU_PROVIDER_OPTIONS_RAW, "CPU")
    log(f"inicializando sesión CPU de respaldo ({CPU_PROVIDER})")
    _cpu_session = new_session(CPU_PROVIDER, options)
    return _cpu_session


def _maybe_unload_cpu() -> None:
    global _cpu_session
    if (_cpu_session is not None and _cpu_session is not _primary_session
            and CPU_FALLBACK_TTL > 0 and time.time() - _cpu_last_used > CPU_FALLBACK_TTL):
        log(f"descargando sesión CPU de respaldo tras {CPU_FALLBACK_TTL}s inactiva")
        _cpu_session = None
        gc.collect()


def load() -> None:
    global _tokenizer, _model_file, _config_file, _input_names, _output_names, _dim
    global _primary_session, _primary_provider
    if _primary_session is not None:
        return
    _model_file, tokenizer_path, _config_file = resolve_model_paths()
    if not Path(tokenizer_path).exists():
        raise RuntimeError(f"no se encontró tokenizer.json en {tokenizer_path}")
    _tokenizer = _load_tokenizer(tokenizer_path)

    # La dimensión se conoce tras abrir una sesión; si el primario falla se
    # usa el respaldo CPU.
    last_err: Optional[Exception] = None
    if PRIMARY_PROVIDER != CPU_PROVIDER:
        try:
            log(f"inicializando proveedor primario {PRIMARY_PROVIDER}")
            options = provider_options(PRIMARY_PROVIDER, PRIMARY_PROVIDER_OPTIONS_RAW, "GPU")
            session = new_session(PRIMARY_PROVIDER, options)
            _primary_session = session
            _primary_provider = PRIMARY_PROVIDER
            log(f"proveedor primario listo: {PRIMARY_PROVIDER}")
        except Exception as exc:
            last_err = exc
            log(f"falló {PRIMARY_PROVIDER}: {exc}; usando {CPU_PROVIDER}")
    if _primary_session is None:
        options = provider_options(CPU_PROVIDER, CPU_PROVIDER_OPTIONS_RAW, "CPU")
        try:
            _primary_session = new_session(CPU_PROVIDER, options)
            _primary_provider = CPU_PROVIDER
            log(f"proveedor activo: {CPU_PROVIDER}")
        except Exception as exc:
            if last_err is not None:
                raise RuntimeError(f"no se pudo iniciar ningún proveedor: {last_err}; CPU: {exc}") from exc
            raise

    _input_names = [i.name for i in _primary_session.get_inputs()]
    _output_names = [o.name for o in _primary_session.get_outputs()]
    _dim = _detect_dim(_primary_session)
    if _dim == 0:
        raise RuntimeError("no se pudo determinar la dimensión del modelo ONNX")
    trim_memory()


def check_auth(authorization: Optional[str]) -> None:
    if not API_KEY:
        return
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="token de ML inválido o ausente")


class EmbedRequest(BaseModel):
    texts: List[str] = Field(min_length=1)
    input_type: str = "passage"


def pool_output(outputs: List[np.ndarray], mask: np.ndarray) -> np.ndarray:
    by_name = dict(zip(_output_names, outputs))
    if "sentence_embedding" in by_name:
        return np.asarray(by_name["sentence_embedding"], dtype=np.float32)
    if "last_hidden_state" in by_name:
        hidden = np.asarray(by_name["last_hidden_state"], dtype=np.float32)
    else:
        hidden = np.asarray(outputs[0], dtype=np.float32)
    mask_f = mask[..., None].astype(np.float32)
    summed = (hidden * mask_f).sum(axis=1)
    counts = np.clip(mask_f.sum(axis=1), 1e-9, None)
    return summed / counts


def _run(session, feed: dict, attention_mask: np.ndarray) -> np.ndarray:
    outputs = session.run(None, feed)
    vectors = pool_output(outputs, attention_mask)
    if np.isnan(vectors).any():
        raise ValueError("salida NaN")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def run_with_fallback(feed: dict, attention_mask: np.ndarray) -> np.ndarray:
    try:
        return _run(_primary_session, feed, attention_mask)
    except Exception as exc:
        if _primary_provider == CPU_PROVIDER:
            raise
        log(f"error/NaN en {_primary_provider}: {exc}; usando CPU de respaldo")
        cpu = _ensure_cpu_session()
        return _run(cpu, feed, attention_mask)


@app.on_event("startup")
def startup() -> None:
    load()


@app.get("/health")
def health():
    load()
    return {"status": "ok", "model": MODEL_NAME, "dim": _dim, "provider": _primary_provider}


@app.post("/embed")
def embed(body: EmbedRequest, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    load()
    if len(body.texts) > MAX_TEXTS:
        raise HTTPException(status_code=413, detail=f"máximo {MAX_TEXTS} textos por lote")

    input_type = (body.input_type or "passage").strip().lower()
    if input_type not in ("query", "passage", "document"):
        input_type = "passage"
    if input_type == "document":
        input_type = "passage"
    e5_prefix = ""
    if "e5" in MODEL_NAME.lower() or "e5" in MODEL_REPO.lower():
        e5_prefix = "query: " if input_type == "query" else "passage: "
    texts = [e5_prefix + t for t in body.texts]

    encodings = _tokenizer.encode_batch(texts)
    input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
    feed = {}
    for name in _input_names:
        if name == "input_ids":
            feed[name] = input_ids
        elif name == "attention_mask":
            feed[name] = attention_mask
        elif name == "token_type_ids":
            feed[name] = np.zeros_like(input_ids)
        else:
            feed[name] = input_ids
    try:
        vectors = run_with_fallback(feed, attention_mask)
        return {"embeddings": vectors.tolist(), "model": MODEL_NAME, "dim": _dim}
    finally:
        _maybe_unload_cpu()
