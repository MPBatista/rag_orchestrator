# -*- coding: utf-8 -*-
"""
Fase 4: decomposicao de queries compostas.

Perguntas que cobrem mais de um topico/aspecto ("X e Y", "alem de X, ...",
comparacoes) sao decompostas em sub-perguntas independentes; cada uma e
recuperada separadamente e os resultados fundidos (merge_ranked) antes do
grading CRAG.

Degradacao graciosa: qualquer falha (LLM fora, JSON invalido) devolve
[question] — o fluxo segue como uma unica query.
"""
import json
import logging
import os
import re
from typing import List

import requests

logger = logging.getLogger(__name__)

DECOMP_ENABLED = os.environ.get("QUERY_DECOMP_ENABLED", "1") != "0"
MAX_SUBQUERIES = 4

# Gate heuristico: evita a chamada ao LLM em perguntas obviamen simples.
_SPLIT_RE = re.compile(
    r"\s+(?:e|al[eé]m(?:\s+(?:disso|de))?|tamb[eé]m|como\s+bem|vs\.?|versus)\s+"
    r"|\?|,",
    re.IGNORECASE,
)


def _looks_compound(question: str) -> bool:
    """Heuristica barata: a pergunta parece Cobrir mais de um aspecto?"""
    q = (question or "").strip()
    if not q:
        return False
    if q.count("?") >= 2:
        return True
    segs = [s.strip(" .;") for s in _SPLIT_RE.split(q)]
    segs = [s for s in segs if len(s) >= 4]
    return len(segs) >= 2


DECOMP_PROMPT = (
    "Voce e um decompositor de perguntas para um sistema de busca (RAG).\n"
    "Decomponha a pergunta em ate {max_subs} sub-perguntas independentes, "
    "cada uma cobrindo um aspecto/topico diferente da pergunta original.\n"
    "Regras:\n"
    "- Se a pergunta ja trata de um unico topico/aspecto, retorne decompose=false.\n"
    "- Cada sub-pergunta deve ser autossuficiente (sem pronomes ambiguos, "
    "com o contexto necessario para busca).\n"
    "- Nao invente topicos; cubra apenas o que a pergunta original pede.\n"
    '- Responda SOMENTE um JSON valido: {{"decompose": true|false, "subqueries": ["...", "..."]}}\n'
    "\n"
    "Pergunta: {question}\n"
    "JSON:"
)


def decompose_query(model_name: str, question: str, timeout: float = 30.0) -> List[str]:
    """
    Devolve as sub-perguntas a recuperar (>=2) ou [question] quando a
    pergunta e simples, a decomposicao esta desligada ou algo falhou.
    """
    if not DECOMP_ENABLED:
        return [question]
    if not _looks_compound(question):
        return [question]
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

        prompt = DECOMP_PROMPT.format(max_subs=MAX_SUBQUERIES, question=question)
        r = requests.post(
            f"{url.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 400,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        text = (
            r.json().get("choices", [{}])[0]
            .get("message", {}).get("content", "").strip()
        )
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return [question]
        data = json.loads(text[start:end + 1])
        if not data.get("decompose"):
            return [question]
        subs: List[str] = []
        seen = set()
        for s in data.get("subqueries") or []:
            s = str(s).strip()
            k = s.lower()
            if s and k not in seen and k != question.strip().lower():
                seen.add(k)
                subs.append(s)
        if len(subs) < 2:
            return [question]
        return subs[:MAX_SUBQUERIES]
    except Exception as exc:
        logger.warning("decomposicao falhou (%s); usando pergunta original", exc)
        return [question]