# =========================================================
# HYBRID RETRIEVAL — BM25 + Dense + RRF Fusion
# =========================================================
"""
Camada de busca híbrida:
1. Busca densa (vetorial) via ChromaDB — já existente.
2. Busca léxica BM25 sobre todos os chunks do corpus (em memória).
3. Fusão dos dois rankings com Reciprocal Rank Fusion (RRF).

O índice BM25 é construído uma vez no startup e atualizado
quando novos documentos são ingeridos (via refresh_bm25()).
"""
import logging
import re
import threading
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Tokenização simples para BM25 (português + inglês)
# ---------------------------------------------------------
_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)

def _tokenize(text: str) -> list[str]:
    """Tokeniza texto em palavras minúsculas."""
    return _TOKEN_RE.findall(text.lower())

# ---------------------------------------------------------
# Índice BM25 em memória
# ---------------------------------------------------------
class BM25Index:
    """
    Índice BM25 simples em memória usando rank_bm25.
    Armazena: ids dos chunks + textos tokenizados.
    """
    def __init__(self):
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._tokenized: list[list[str]] = []
        self._bm25 = None
        self._lock = threading.Lock()
        self._dirty = True  # precisa rebuild?

    def build_from_collection(self, collection) -> int:
        """
        Constrói o índice BM25 a partir de todos os chunks do ChromaDB.
        Retorna o número de documentos indexados.
        """
        logger.info("Construindo índice BM25...")
        all_ids = []
        all_docs = []

        # Paginar por lotes de 5000 para não estourar memória/SQLite
        batch_size = 5000
        offset = 0
        total = collection.count()
        
        while offset < total:
            result = collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents"]
            )
            ids = result.get("ids", [])
            docs = result.get("documents", [])
            
            if not ids:
                break
                
            all_ids.extend(ids)
            all_docs.extend(docs)
            offset += batch_size
        
        with self._lock:
            self._ids = all_ids
            self._texts = all_docs
            self._tokenized = [_tokenize(d) for d in all_docs]

            if not self._tokenized or not any(self._tokenized):
                self._bm25 = None
                self._dirty = False
                logger.info("Índice BM25 vazio: nenhum chunk tokenizado disponível.")
                return 0

            # Construir objeto BM25
            try:
                from rank_bm25 import BM25Okapi
                self._bm25 = BM25Okapi(self._tokenized)
            except ImportError:
                logger.warning("rank_bm25 não instalado; índice léxico desativado.")
                self._bm25 = None

            self._dirty = False

        logger.info(f"Índice BM25 construído: {len(all_ids)} chunks.")
        return len(all_ids)

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        """
        Busca BM25. Retorna lista de (id, score) ordenada por relevância.
        """
        if self._bm25 is None or self._dirty:
            return []
        
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        
        scores = self._bm25.get_scores(query_tokens)
        
        # Pegar top_k índices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        return [(self._ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]

    @property
    def size(self) -> int:
        return len(self._ids)

# ---------------------------------------------------------
# Instância global (singleton)
# ---------------------------------------------------------
_bm25_index: Optional[BM25Index] = None
_bm25_lock = threading.Lock()

def get_bm25_index() -> BM25Index:
    """Retorna a instância global do índice BM25."""
    global _bm25_index
    if _bm25_index is None:
        with _bm25_lock:
            if _bm25_index is None:
                _bm25_index = BM25Index()
    return _bm25_index

def init_bm25(collection) -> int:
    """Inicializa o índice BM25 a partir do ChromaDB."""
    idx = get_bm25_index()
    return idx.build_from_collection(collection)

def refresh_bm25(collection) -> int:
    """Reconstrói o índice BM25 (chamar após ingestão de novos docs)."""
    idx = get_bm25_index()
    return idx.build_from_collection(collection)

# ---------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------
def reciprocal_rank_fusion(
    dense_results: list[tuple[str, float]],  # [(id, score), ...]
    sparse_results: list[tuple[str, float]], # [(id, score), ...]
    k: int = 60,  # constante RRF (padrão da literatura)
    top_n: int = 50
) -> list[tuple[str, float]]:
    """
    Fusão de dois rankings usando Reciprocal Rank Fusion.
    
    RRF_score(d) = Σ 1 / (k + rank_i(d))
    
    Retorna lista de (id, rrf_score) ordenada por relevância combinada.
    """
    scores: dict[str, float] = {}
    
    # Dense results
    for rank, (doc_id, _) in enumerate(dense_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    
    # Sparse (BM25) results
    for rank, (doc_id, _) in enumerate(sparse_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    
    # Ordenar por score RRF decrescente
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]

# ---------------------------------------------------------
# Busca híbrida completa
# ---------------------------------------------------------
def hybrid_retrieve(
    collection,
    query: str,
    dense_top_k: int = 50,
    sparse_top_k: int = 50,
    fusion_top_n: int = 50
) -> list[tuple[str, float]]:
    """
    Busca híbrida: densa + BM25 + RRF.
    
    Retorna lista de (chunk_id, rrf_score) ordenada por relevância combinada.
    """
    # 1. Busca densa (vetorial) via ChromaDB
    dense_results_raw = collection.query(
        query_texts=[query],
        n_results=dense_top_k,
        include=["distances"]
    )
    
    dense_ids = dense_results_raw.get("ids", [[]])[0]
    dense_distances = dense_results_raw.get("distances", [[]])[0]
    
    # Converter distâncias em scores (menor distância = maior score)
    # Usamos 1 / (1 + distance) para normalizar
    dense_results = [
        (doc_id, 1.0 / (1.0 + dist))
        for doc_id, dist in zip(dense_ids, dense_distances)
    ]
    
    # 2. Busca léxica BM25
    idx = get_bm25_index()
    sparse_results = idx.search(query, top_k=sparse_top_k)
    
    # 3. Fusão RRF
    fused = reciprocal_rank_fusion(
        dense_results,
        sparse_results,
        k=60,
        top_n=fusion_top_n
    )
    
    return fused

# ---------------------------------------------------------
# Helper: buscar documentos por IDs no ChromaDB
# ---------------------------------------------------------
def get_documents_by_ids(collection, ids: list[str]) -> list[dict]:
    """
    Busca documentos do ChromaDB por uma lista de IDs.
    Retorna lista de dicts com 'id', 'text', 'metadata'.
    """
    if not ids:
        return []
    
    # Buscar em lotes de 500 para não estourar SQLite
    results = []
    batch_size = 500
    
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        res = collection.get(
            ids=batch_ids,
            include=["documents", "metadatas"]
        )
        
        for doc_id, doc, meta in zip(
            res.get("ids", []),
            res.get("documents", []),
            res.get("metadatas", [])
        ):
            results.append({
                "id": doc_id,
                "text": doc,
                "metadata": meta or {}
            })
    
    return results


# ---------------------------------------------------------
# Fase 3: enriquecer resultados com metadados de citacao
# ---------------------------------------------------------
def _enrich_with_sources(collection, results: list[dict]) -> list[dict]:
    """
    Anexa 'source' e 'chunk_index' (metadados do ChromaDB) aos resultados
    finais para citacao. Saidada: [{text, score, id?, source?, chunk_index?}].
    """
    out: list[dict] = []
    pending: list[dict] = []
    for r in results:
        item = {"text": r.get("text", ""), "score": r.get("score", 0.0)}
        if r.get("id"):
            item["id"] = r["id"]
        meta = r.get("metadata") or {}
        if meta.get("source"):
            item["source"] = meta["source"]
            if meta.get("chunk_index") is not None:
                item["chunk_index"] = meta["chunk_index"]
        else:
            pending.append(item)
        out.append(item)

    pending = [i for i in pending if i.get("id")]
    if pending:
        by_id = {
            d["id"]: d
            for d in get_documents_by_ids(collection, [i["id"] for i in pending])
        }
        for item in pending:
            meta = (by_id.get(item["id"]) or {}).get("metadata") or {}
            if meta.get("source"):
                item["source"] = meta["source"]
            if meta.get("chunk_index") is not None:
                item["chunk_index"] = meta["chunk_index"]
    return out


# ---------------------------------------------------------
# Fase 1: wrapper no formato do pipeline (drop-in p/ main.py)
# ---------------------------------------------------------
def hybrid_search_docs(collection, query: str, top_k: int = 10) -> list[dict]:
    """
    Busca híbrida (densa + BM25 + RRF) + reranker cross-encoder (Fase 1).
    Funde os rankings densa e léxica, reordena os candidatos com o
    cross-encoder (quando disponível) e retorna [{"text", "score"}].
    """
    fused = hybrid_retrieve(collection, query, dense_top_k=50, sparse_top_k=50, fusion_top_n=50)
    if not fused:
        return []

    idx = get_bm25_index()
    id_to_text = dict(zip(idx._ids, idx._texts))

    candidates: list[dict] = []
    missing_ids: list[str] = []
    for doc_id, score in fused:
        text = id_to_text.get(doc_id)
        if text is None:
            missing_ids.append(doc_id)
        else:
            candidates.append({"id": doc_id, "text": text, "score": float(score)})

    # Fallback: IDs fora do índice BM25 (ingeridos após o build)
    if missing_ids:
        for doc in get_documents_by_ids(collection, missing_ids):
            candidates.append({
                "id": doc.get("id"),
                "text": doc["text"],
                "score": 0.0,
                "metadata": doc.get("metadata") or {},
            })

    # Reranker cross-encoder: reordena os candidatos para o top_k final.
    # Degradação graciosa: sem modelo, mantém a ordem RRF.
    try:
        from app.retrieval.cross_encoder_rerank import rerank_topk
        ranked = rerank_topk(query, candidates, top_k=top_k)
    except Exception:
        ranked = candidates[:top_k]

    # Fase 3: anexa source/chunk_index (citacoes) aos resultados finais
    return _enrich_with_sources(collection, ranked)
