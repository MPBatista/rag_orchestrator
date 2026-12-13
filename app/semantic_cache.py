# -*- coding: utf-8 -*-
"""
Fase 5: cache semantico de respostas do /v1/rag/query.

Perguntas semanticamente similares (cosine >= SEMANTIC_CACHE_THRESHOLD,
default 0.92) reutilizam a resposta anterior sem rodar retrieval + LLM.

- Embeddings com o mesmo embedder do RAG (settings.embedder, all-MiniLM-L6-v2).
- TTL (SEMANTIC_CACHE_TTL, default 24h) + LRU (SEMANTIC_CACHE_MAX_ENTRIES, default 500).
- Persistencia atomica em JSON (SEMANTIC_CACHE_FILE, default /cache/semantic_cache.json).
- Degradação graciosa: qualquer falha vira None / no-op — o cache nunca quebra a query.
"""
import json
import logging
import os
import threading
import time
import uuid
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

CACHE_ENABLED = os.environ.get("SEMANTIC_CACHE_ENABLED", "1") != "0"
THRESHOLD = float(os.environ.get("SEMANTIC_CACHE_THRESHOLD", "0.85"))
TTL = float(os.environ.get("SEMANTIC_CACHE_TTL", "86400"))
MAX_ENTRIES = int(os.environ.get("SEMANTIC_CACHE_MAX_ENTRIES", "500"))
CACHE_FILE = os.environ.get("SEMANTIC_CACHE_FILE", "/cache/semantic_cache.json")

_lock = threading.RLock()
_entries = {}      # key -> {"key", "q", "payload", "ts"}
_vecs = []         # [(key, np.ndarray normalizado)]
_dirty = False
_loaded = False
_flush_thread = None


def _normalize(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _encode(texts):
    from app.settings import embedder
    return embedder.encode(texts, batch_size=64, show_progress_bar=False)


def _ensure_loaded():
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        now = time.time()
        n = 0
        for e in data:
            try:
                if now - float(e.get("ts", 0)) > TTL:
                    continue
                _entries[e["key"]] = e
                n += 1
            except Exception:
                continue
        logger.info("semantic_cache: %d entradas carregadas de %s", n, CACHE_FILE)
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("semantic_cache: falha ao carregar (%s)", exc)


def _ensure_vecs():
    global _vecs
    if _vecs or not _entries:
        return
    keys = list(_entries.keys())
    embs = _encode([_entries[k]["q"] for k in keys])
    _vecs = [(k, _normalize(np.asarray(e, dtype="float32"))) for k, e in zip(keys, embs)]
    logger.info("semantic_cache: indice semantico construido (%d perguntas)", len(_vecs))


def _flush():
    global _dirty
    with _lock:
        if not _dirty:
            return
        _dirty = False
        now = time.time()
        expired = [k for k, e in _entries.items() if now - float(e.get("ts", 0)) > TTL]
        if expired:
            for k in expired:
                _entries.pop(k, None)
            _vecs[:] = [kv for kv in _vecs if kv[0] in _entries]
        try:
            d = os.path.dirname(CACHE_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = CACHE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(list(_entries.values()), f, ensure_ascii=False)
            os.replace(tmp, CACHE_FILE)
        except Exception as exc:
            logger.warning("semantic_cache: falha ao persistir (%s)", exc)


def _flush_loop():
    while True:
        time.sleep(30)
        try:
            _flush()
        except Exception:
            logger.exception("semantic_cache: flush thread falhou")


def _ensure_flush_thread():
    global _flush_thread
    with _lock:
        if _flush_thread is None or not _flush_thread.is_alive():
            _flush_thread = threading.Thread(target=_flush_loop, daemon=True)
            _flush_thread.start()


def cache_lookup(question: str) -> Optional[dict]:
    """Payload em cache se existe pergunta similar (cosine >= THRESHOLD, dentro do TTL)."""
    if not CACHE_ENABLED:
        return None
    try:
        _ensure_loaded()
        with _lock:
            _ensure_vecs()
            if not _vecs:
                return None
            qv = _normalize(np.asarray(_encode([question])[0], dtype="float32"))
            best_key, best_sim = None, -1.0
            for k, v in _vecs:
                sim = float(np.dot(qv, v))
                if sim > best_sim:
                    best_key, best_sim = k, sim
            entry = _entries.get(best_key) if best_key else None
            if entry is None or best_sim < THRESHOLD:
                return None
            if time.time() - float(entry.get("ts", 0)) > TTL:
                return None
        logger.info("semantic_cache: HIT (sim=%.3f) '%.60s'", best_sim, question)
        return entry.get("payload")
    except Exception as exc:
        logger.warning("semantic_cache: lookup falhou (%s)", exc)
        return None


def cache_store(question: str, payload: dict) -> None:
    """Guarda a resposta no cache (LRU + TTL). No-op se desativado."""
    if not CACHE_ENABLED:
        return
    try:
        global _dirty
        _ensure_loaded()
        _ensure_flush_thread()
        qv = _normalize(np.asarray(_encode([question])[0], dtype="float32"))
        key = uuid.uuid4().hex
        with _lock:
            _entries[key] = {"key": key, "q": question, "payload": payload, "ts": time.time()}
            _vecs.append((key, qv))
            if len(_entries) > MAX_ENTRIES:
                drop = sorted(_entries.items(), key=lambda kv: kv[1].get("ts", 0))[
                    : len(_entries) - MAX_ENTRIES
                ]
                for k, _ in drop:
                    _entries.pop(k, None)
                _vecs[:] = [kv for kv in _vecs if kv[0] in _entries]
            _dirty = True
        logger.info("semantic_cache: STORE '%.60s' (%d entradas)", question, len(_entries))
    except Exception as exc:
        logger.warning("semantic_cache: store falhou (%s)", exc)


def cache_clear() -> int:
    """Limpa todo o cache (memoria + arquivo). Devolve quantas entradas removeram."""
    global _dirty
    _ensure_loaded()
    with _lock:
        n = len(_entries)
        _entries.clear()
        _vecs[:] = []
        _dirty = False
    try:
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)
    except Exception as exc:
        logger.warning("semantic_cache: falha ao remover arquivo (%s)", exc)
    logger.info("semantic_cache: limpo (%d entradas)", n)
    return n
