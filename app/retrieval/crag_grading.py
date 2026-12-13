# -*- coding: utf-8 -*-
"""
Fase 2 (CRAG): portão de qualidade da recuperação antes de gerar a resposta.

Classifica o resultado do retrieve+rerank em três ramos (blueprint CRAG):
  - CORRECT   -> gera resposta normalmente
  - AMBIGUOUS -> reescreve a query via LLM, re-recupera, faz merge e re-gradua
  - INCORRECT -> recusa com elegância (sem chamar o LLM, sem alucinar)

O grading usa o score do cross-encoder (escala 0-1). Se o reranker estiver
indisponível (scores em escala RRF ~0.01-0.05), o grading é DESATIVADO
(grade=SKIPPED) para não classificar tudo como incorreto por engano.

Thresholds configuráveis por env:
  CRAG_ENABLED=***  CRAG_CORRECT_THRESHOLD=0.35  CRAG_INCORRECT_THRESHOLD=0.15
"""
import logging
import os
from typing import Optional

import requests

logger = logging.getLogger("rag.crag")

CRAG_ENABLED = os.environ.get("CRAG_ENABLED", "1") != "0"
CORRECT_THRESHOLD = float(os.environ.get("CRAG_CORRECT_THRESHOLD", "0.35"))
INCORRECT_THRESHOLD = float(os.environ.get("CRAG_INCORRECT_THRESHOLD", "0.15"))

REFUSAL_MESSAGE = (
    "Não encontrei informações suficientes na base de conhecimento para "
    "responder a esta pergunta com confiabilidade. Tente reformular com "
    "outros termos, ou verifique se o documento relevante foi ingerido no RAG."
)

REWRITE_PROMPT = (
    "Você é um reescritor de perguntas para busca em uma base de documentos "
    "técnicos. Reescreva a pergunta do usuário em uma versão mais objetiva e "
    "completa para busca semântica. Mantenha o idioma original. NÃO responda "
    "à pergunta. Responda apenas com a pergunta reescrita.\n\n"
    "Pergunta: {question}\n"
    "Pergunta reescrita:"
)


def _reranker_active() -> bool:
    """True se o cross-encoder está carregado (scores em escala 0-1)."""
    try:
        from app.retrieval import cross_encoder_rerank as ce
        return ce.is_loaded()
    except AttributeError:
        return True  # versão antiga do módulo sem is_loaded(): assume ativa
    except Exception:
        return False


def grade_results(ranked: list) -> dict:
    """
    Gradua o resultado do retrieve (lista [{text, score}]) -> dict com
    grade (CORRECT|AMBIGUOUS|INCORRECT|SKIPPED), top_score e note.
    """
    if not ranked:
        return {"grade": "INCORRECT", "top_score": 0.0, "note": "nenhum documento recuperado", "corrective": None}
    top_score = float(ranked[0].get("score", 0.0) or 0.0)
    if not _reranker_active():
        return {
            "grade": "SKIPPED",
            "top_score": top_score,
            "note": "reranker indisponível (escala RRF) — grading desativado",
            "corrective": None,
        }
    if top_score >= CORRECT_THRESHOLD:
        return {"grade": "CORRECT", "top_score": top_score, "note": "", "corrective": None}
    if top_score >= INCORRECT_THRESHOLD:
        return {"grade": "AMBIGUOUS", "top_score": top_score, "note": "", "corrective": None}
    return {"grade": "INCORRECT", "top_score": top_score, "note": "", "corrective": None}


def rewrite_query(model_name: str, question: str, timeout: float = 30.0) -> Optional[str]:
    """
    Reescreve a pergunta via LLM para o ramo AMBIGUOUS. Devolve None em
    qualquer falha (o chamador então segue sem re-recuperação).
    """
    try:
        from app.settings import get_model_url
        from app.llm import _get_model_api_key, _resolve_model_id

        url = get_model_url(model_name)
        headers = {"Content-Type": "application/json"}
        api_key = _get_model_api_key(model_name)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            model_id = _resolve_model_id(url)
        except Exception:
            model_id = "/model"

        prompt = REWRITE_PROMPT.format(question=question)
        r = requests.post(
            f"{url.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 150,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        text = (
            r.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        )
        # limpeza defensiva: aspas, prefixos e quebras
        for prefix in ("Pergunta reescrita:", "Reescrita:", "Resposta:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
        text = text.strip().strip('"').strip("'").split("\n")[0].strip()
        if not text or len(text) > 500:
            return None
        if text.strip().lower() == question.strip().lower():
            return None  # nada mudou: re-recuperar seria inútil
        return text
    except Exception:
        logger.warning("rewrite_query falhou", exc_info=True)
        return None


def merge_ranked(primary: list, secondary: list) -> list:
    """
    Une duas listas ranqueadas por score, deduplicando por texto (200 chars)
    e mantendo o maior score de cada chunk. Resultado ordenado por score desc.
    """
    best = {}
    for d in list(primary) + list(secondary):
        key = (d.get("text") or "")[:200]
        if not key:
            continue
        cur = best.get(key)
        if cur is None or float(d.get("score", 0) or 0) > float(cur.get("score", 0) or 0):
            best[key] = d
    return sorted(best.values(), key=lambda d: float(d.get("score", 0) or 0), reverse=True)