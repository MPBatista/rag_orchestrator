import logging
import os
import tempfile
import time
import uuid
from fastapi import Request, UploadFile, File, Form, HTTPException, FastAPI
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from app.ingestion.pipeline import ingest_folder, ingest_text, ingest_text_content
from app.retrieval.retrieve import retrieve, get_total_chunks
from app.retrieval.rerank import rerank
from app.retrieval.hybrid_retrieval import hybrid_search_docs, init_bm25, refresh_bm25
from app.retrieval import query_decomposition
from app import semantic_cache
from app.retrieval.crag_grading import (
    grade_results,
    rewrite_query,
    merge_ranked,
    REFUSAL_MESSAGE,
    CRAG_ENABLED,
)
from app.chat.chat import generate_answer
from app.chat.schemas import ChatRequest
from app.llm import generate_llm_answer, _call_model
from app.settings import (
    healthcheck_all,
    LLM_MODELS,
    FALLBACK_ORDER,
    get_model_url,
    embedder,
    collection,
)
from app.ingestion.loader import load_file

logger = logging.getLogger("rag.main")

# ---------------------------------------------------------
# SCHEMAS
# ---------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model: str = "main_llm"
    top_k: int = Field(default=5, ge=1, le=20)
    grade: bool = True
    decompose: bool = True
    use_cache: bool = True

class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)

class OpenAIChatMessage(BaseModel):
    role: str
    content: str

class OpenAIChatRequest(BaseModel):
    model: str = "main_llm"
    messages: List[OpenAIChatMessage]
    temperature: float = 0.2
    max_tokens: int = 512
    use_rag: bool = False
    top_k: int = 5

app = FastAPI(
    title="RAG Orchestrator",
    description="Orquestrador RAG e Gateway Multi-Modelo compatível com OpenAI",
    version="2.0.0"
)


def _safe_refresh_bm25():
    """Atualiza o índice BM25 após ingestão, sem derrubar a request."""
    try:
        n = refresh_bm25(collection)
        logger.info("Índice BM25 atualizado: %s chunks", n)
    except Exception:
        logger.exception("Falha ao atualizar índice BM25")

@app.on_event("startup")
def _init_hybrid_index():
    """Fase 1: constrói o índice BM25 uma única vez no startup."""
    try:
        n = init_bm25(collection)
        logger.info("Índice BM25 pronto no startup: %s chunks", n)
    except Exception:
        logger.exception("Falha ao construir índice BM25 no startup")

    try:
        from app.retrieval.cross_encoder_rerank import preload as _preload_reranker
        _preload_reranker()
        logger.info("Pré-carga do reranker cross-encoder iniciada (thread daemon)")
    except Exception:
        logger.exception("Falha ao pré-carregar reranker cross-encoder")

# ---------------------------------------------------------
# 1. SAÚDE E OBSERVABILIDADE (/health, /v1/rag/stats)
# ---------------------------------------------------------
@app.get("/health", tags=["System"])
def health() -> Dict[str, Any]:
    return {
        "orchestrator": "ok",
        "backends": healthcheck_all()
    }

@app.get("/v1/rag/stats", tags=["RAG"])
@app.get("/stats", include_in_schema=False)
def get_stats():
    try:
        try:
            total_chunks = get_total_chunks()
            vector_db_status = "connected"
        except Exception as db_err:
            logger.warning(f"Falha ao conectar no ChromaDB: {db_err}")
            total_chunks = 0
            vector_db_status = "disconnected"

        models_health = healthcheck_all()

        return {
            "status": "ok" if vector_db_status == "connected" else "degraded",
            "knowledge_base": {
                "vector_db": vector_db_status,
                "total_chunks": total_chunks,
            },
            "models": {
                "configured": LLM_MODELS,
                "fallback_order": FALLBACK_ORDER,
                "health": models_health
            }
        }
    except Exception as e:
        logger.exception("Erro ao coletar estatísticas em /v1/rag/stats")
        raise HTTPException(status_code=500, detail=f"Erro ao obter estatísticas: {str(e)}")

# ---------------------------------------------------------
# 2. MODELOS (/v1/models - PADRÃO OPENAI + ALIAS LEGADO /models)
# ---------------------------------------------------------
@app.get("/v1/models", tags=["OpenAI Compatible"])
def list_models_openai():
    health_results = healthcheck_all()
    data = []
    for model_name, url in LLM_MODELS.items():
        model_status = health_results["models"].get(model_name, "unhealthy")
        data.append({
            "id": model_name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": url,
            "healthy": model_status == "healthy"
        })
    return {
        "object": "list",
        "data": data,
        "fallback_order": FALLBACK_ORDER
    }

@app.get("/models", include_in_schema=False)
def get_available_models_legacy():
    health_results = healthcheck_all()
    available_models = []
    for model_name, url in LLM_MODELS.items():
        model_status = health_results["models"].get(model_name, "unhealthy")
        available_models.append({
            "name": model_name,
            "url": url,
            "healthy": model_status == "healthy"
        })
    return {
        "available_models": available_models,
        "fallback_order": FALLBACK_ORDER
    }
# ---------------------------------------------------------
# 3. EMBEDDINGS (/v1/embeddings - PADRÃO OPENAI)
# ---------------------------------------------------------
@app.post("/v1/embeddings", tags=["OpenAI Compatible"])
@app.post("/embeddings", include_in_schema=False)
def create_embeddings(req: dict):
    texts = req.get("input", [])
    if isinstance(texts, str):
        texts = [texts]

    if not texts or not isinstance(texts, list):
        raise HTTPException(status_code=400, detail="Campo 'input' é obrigatório (string ou lista de strings)")

    vectors = embedder.encode(
        texts,
        device="cpu",
        convert_to_numpy=True,
        show_progress_bar=False
    ).tolist()

    return {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "embedding": vec,
                "index": i
            }
            for i, vec in enumerate(vectors)
        ],
        "model": req.get("model", "all-MiniLM-L6-v2"),
        "usage": {
            "prompt_tokens": sum(len(t.split()) for t in texts),
            "total_tokens": sum(len(t.split()) for t in texts)
        }
    }

# ---------------------------------------------------------
# 4. CHAT COMPLETIONS (/v1/chat/completions + ALIASES LEGADOS)
# ---------------------------------------------------------
@app.post("/v1/chat/completions", tags=["OpenAI Compatible"])
def openai_chat_completions(req: OpenAIChatRequest):
    user_messages = [m.content for m in req.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="Nenhuma mensagem com role 'user' encontrada.")

    question = user_messages[-1]
    system_context = "\n".join(m.content for m in req.messages if m.role == "system")

    if req.use_rag:
        try:
            ranked = hybrid_search_docs(collection, question, top_k=req.top_k)
        except Exception:
            logger.exception("busca híbrida falhou no chat; fallback densa+rerank")
            docs = retrieve(question)
            ranked = rerank(question, docs)[: req.top_k]
        rag_context = "\n\n".join(d["text"] for d in ranked)
        context = f"{system_context}\n\n{rag_context}".strip()
    else:
        context = system_context

    try:
        answer = generate_llm_answer(req.model, question, context)
    except Exception as e:
        logger.exception("Falha em /v1/chat/completions")
        raise HTTPException(status_code=502, detail=str(e))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": answer
                },
                "finish_reason": "stop"
            }
        ]
    }

@app.post("/chat", include_in_schema=False)
def chat_legacy(req: ChatRequest):
    return generate_answer(
        question=req.question,
        model=req.model,
        context=req.context,
        temperature=req.temperature,
        max_tokens=req.max_tokens
    )

@app.post("/v1/chat/direct/{model}", tags=["Chat"])
@app.post("/direct/{model}", include_in_schema=False)
def direct_chat(model: str, body: ChatRequest) -> Dict[str, Any]:
    if model not in LLM_MODELS:
        raise HTTPException(status_code=404, detail=f"Modelo '{model}' não existe.")

    try:
        answer = _call_model(
            model_name=model,
            question=body.question,
            context=body.context
        )
        return {
            "model_used": model,
            "answer": answer
        }
    except Exception as e:
        logger.exception("direct_chat falhou para modelo %s", model)
        raise HTTPException(
            status_code=502,
            detail=f"Erro ao chamar modelo '{model}': {str(e)}"
        )
# ---------------------------------------------------------
# 5. PIPELINE RAG (/v1/rag/documents, /v1/rag/retrieve, /v1/rag/query)
# ---------------------------------------------------------
@app.post("/v1/rag/documents", tags=["RAG"])
@app.post("/ingest", include_in_schema=False)
async def ingest(
    request: Request,
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    folder: Optional[str] = Form(None),
):
    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(400, "JSON inválido")

        if "folder" in data:
            _res = ingest_folder(data["folder"])
            _safe_refresh_bm25()
            return {"ingested_chunks": _res}

        if "text" in data:
            source = data.get("source", "text_input")
            _res = ingest_text_content(data["text"], source=source)
            _safe_refresh_bm25()
            return _res

        raise HTTPException(400, "Envie 'folder' ou 'text' no JSON")

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        if file:
            content = await file.read()
            if not content:
                raise HTTPException(400, "Arquivo vazio")

            suffix = os.path.splitext(file.filename or "")[1].lower()
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(content)
                    tmp_path = tmp.name

                extracted_text = load_file(tmp_path)
                if not extracted_text or not extracted_text.strip():
                    raise HTTPException(400, f"Nenhum texto extraível de '{file.filename}'")

                result = ingest_text_content(extracted_text, source=file.filename)
                _safe_refresh_bm25()
                return {"filename": file.filename, **result}
            except HTTPException:
                raise
            except Exception:
                logger.exception("ingest falhou ao processar arquivo %s", file.filename)
                raise HTTPException(500, f"Falha ao processar '{file.filename}'")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        if folder:
            _res = ingest_folder(folder)
            _safe_refresh_bm25()
            return {"ingested_chunks": _res}
        if text:
            _res = ingest_text_content(text, source="text_input")
            _safe_refresh_bm25()
            return _res

    raise HTTPException(400, "Envie um arquivo via multipart/form-data ou 'folder'/'text' via JSON.")

@app.post("/v1/rag/retrieve", tags=["RAG"])
def rag_retrieve_only(req: RetrieveRequest):
    """
    Executa apenas a busca semântica + rerank sem chamar o LLM.
    """
    try:
        try:
            ranked = hybrid_search_docs(collection, req.question, top_k=req.top_k)
        except Exception:
            logger.exception("busca híbrida falhou; fallback densa+rerank")
            docs = retrieve(req.question)
            ranked = rerank(req.question, docs)
        return {
            "question": req.question,
            "results": ranked[: req.top_k]
        }
    except Exception:
        logger.exception("retrieve falhou")
        raise HTTPException(502, "Falha na etapa de busca semântica/rerank")

def _format_context_with_sources(top: List[Dict[str, Any]]) -> str:
    """Fase 3: monta o contexto rotulando cada chunk com sua fonte (citacoes)."""
    parts = []
    for i, d in enumerate(top, 1):
        src = d.get("source")
        if src:
            chunk = d.get("chunk_index")
            label = f"[Fonte {i}: {src}" + (f", chunk {chunk}" if chunk is not None else "") + "]"
            parts.append(f"{label}\n{d.get('text', '')}")
        else:
            parts.append(f"[Fonte {i}]\n{d.get('text', '')}")
    return "\n\n".join(parts)


@app.post("/v1/rag/query", tags=["RAG"])
@app.post("/query", include_in_schema=False)
def query(req: QueryRequest):
    if req.model not in LLM_MODELS:
        raise HTTPException(
            404,
            f"Modelo '{req.model}' desconhecido. Disponíveis: {list(LLM_MODELS.keys())}",
        )

    # ---- Fase 5: cache semantico (hit -> resposta sem pipeline) ----
    if req.use_cache:
        cached = semantic_cache.cache_lookup(req.question)
        if cached is not None:
            out = dict(cached)
            out["cached"] = True
            return out

    try:
        # ---- Fase 4: decompor perguntas compostas em sub-queries ----
        subs = [req.question]
        if req.decompose:
            subs = query_decomposition.decompose_query(req.model, req.question)
        if len(subs) > 1:
            per = max(2, req.top_k // len(subs))
            lists: list = []
            for sub in subs:
                try:
                    lists.append(hybrid_search_docs(collection, sub, top_k=per))
                except Exception:
                    logger.exception("recuperacao da subquery falhou: %s", sub)
            lists = [l for l in lists if l]
            top = lists[0] if lists else []
            for lst in lists[1:]:
                top = merge_ranked(top, lst)
            top = top[: req.top_k]
        else:
            try:
                ranked = hybrid_search_docs(collection, req.question, top_k=req.top_k)
            except Exception:
                logger.exception("busca híbrida falhou; fallback densa+rerank")
                docs = retrieve(req.question)
                ranked = rerank(req.question, docs)
            top = ranked[: req.top_k]

        # ---- CRAG grading (Fase 2): portao de qualidade antes de gerar ----
        grading = {"grade": "SKIPPED", "top_score": None, "corrective": None, "note": ""}
        refused = False
        if req.grade and CRAG_ENABLED:
            grading = grade_results(top)
            if grading["grade"] == "AMBIGUOUS":
                rewritten = rewrite_query(req.model, req.question)
                grading["corrective"] = {"rewritten_query": rewritten, "re_retrieved": False}
                if rewritten:
                    try:
                        ranked2 = hybrid_search_docs(collection, rewritten, top_k=req.top_k)
                    except Exception:
                        logger.exception("re-recuperacao (query reescrita) falhou")
                        ranked2 = []
                    if ranked2:
                        top = merge_ranked(top, ranked2[: req.top_k])[: req.top_k]
                        grading = grade_results(top)
                        grading["corrective"] = {
                            "rewritten_query": rewritten,
                            "re_retrieved": True,
                            "merged_top_k": len(top),
                        }
            if grading["grade"] == "INCORRECT":
                refused = True

        if refused:
            payload = {
                "model_used": req.model,
                "question": req.question,
                "subqueries": subs,
                "context_docs": [],
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "grading": grading,
            }
            if req.use_cache:
                semantic_cache.cache_store(req.question, payload)
            return {**payload, "cached": False}

        context = _format_context_with_sources(top)
        answer = generate_llm_answer(req.model, req.question, context)
    except Exception:
        logger.exception("query falhou")
        raise HTTPException(502, "Pipeline RAG indisponível (retrieve/rerank/LLM)")

    payload = {
        "model_used": req.model,
        "question": req.question,
        "subqueries": subs,
        "context_docs": top,
        "answer": answer,
        "refused": False,
        "grading": grading,
    }
    if req.use_cache:
        semantic_cache.cache_store(req.question, payload)
    return {**payload, "cached": False}
@app.delete("/v1/rag/cache", tags=["RAG"])
def clear_semantic_cache():
    """
    Limpa o cache semantico de respostas (Fase 5).
    """
    removed = semantic_cache.cache_clear()
    return {"removed": removed}

@app.get("/v1/rag/documents", tags=["RAG"])
def list_documents():
    """
    Lista todos os documentos únicos indexados no ChromaDB e a contagem de chunks de cada um.
    """
    try:
        batch_size = 5000
        sources: Dict[str, int] = {}
        total_chunks = 0
        offset = 0
        while True:
            data = collection.get(limit=batch_size, offset=offset, include=["metadatas"])
            metadatas = data.get("metadatas") or []
            if not metadatas:
                break
            for meta in metadatas:
                src = (meta or {}).get("source", "unknown")
                sources[src] = sources.get(src, 0) + 1
            total_chunks += len(metadatas)
            if len(metadatas) < batch_size:
                break
            offset += batch_size

        documents = [
            {"source": src, "chunks": count}
            for src, count in sorted(sources.items())
        ]

        return {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "documents": documents,
        }
    except Exception as e:
        logger.exception("Falha ao listar documentos em /v1/rag/documents")
        raise HTTPException(status_code=500, detail=f"Erro ao listar documentos: {str(e)}")


@app.delete("/v1/rag/documents/{source:path}", tags=["RAG"])
def delete_document(source: str):
    """
    Remove todos os chunks associados a um documento específico (metadado 'source').
    """
    try:
        existing = collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []

        if not ids:
            raise HTTPException(
                status_code=404,
                detail=f"Nenhum documento encontrado com source='{source}'"
            )

        collection.delete(ids=ids)
        return {
            "status": "deleted",
            "source": source,
            "deleted_chunks": len(ids),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Falha ao remover documento %s", source)
        raise HTTPException(status_code=500, detail=f"Erro ao remover documento: {str(e)}")
