# -*- coding: utf-8 -*-
"""
Fase 1 (reranker): cross-encoder para reordenar candidatos da busca híbrida.
Modelo: BAAI/bge-reranker-base (CPU). Carregado uma única vez (singleton thread-safe).
Se o modelo não estiver disponível, rerank_topk devolve os candidatos inalterados.
"""
import os
import threading

MODEL_PATH = os.environ.get("CROSS_ENCODER_MODEL", "/models/bge-reranker-base")

_model = None
_failed = False
_lock = threading.Lock()


def get_reranker():
    """Singleton thread-safe do CrossEncoder; None se indisponível."""
    global _model, _failed
    if _model is not None or _failed:
        return _model
    with _lock:
        if _model is None and not _failed:
            try:
                from sentence_transformers import CrossEncoder
                _model = CrossEncoder(MODEL_PATH, device="cpu", max_length=512)
            except Exception:
                _failed = True
    return _model


def preload():
    """Pré-carrega o modelo em thread daemon (chamar no startup)."""
    t = threading.Thread(target=get_reranker, daemon=True)
    t.start()
    return t


def rerank_topk(query: str, docs: list, top_k: int = 10) -> list:
    """
    Reordena docs ([{"text","score"}]) por relevância do cross-encoder.
    Degradação graciosa: sem modelo ou em erro, devolve docs[:top_k].
    """
    if not docs:
        return []
    model = get_reranker()
    if model is None:
        return docs[:top_k]
    try:
        pairs = [(query, d["text"]) for d in docs]
        scores = model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)
        out = []
        for d, s in ranked[:top_k]:
            item = dict(d)  # preserva id/metadata (Fase 3: citacoes)
            item["score"] = float(s)
            out.append(item)
        return out
    except Exception:
        return docs[:top_k]


def is_loaded() -> bool:
    """True se o cross-encoder ja esta carregado em memoria."""
    with _lock:
        return _model is not None
