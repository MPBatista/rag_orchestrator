from app.ingestion.loader import load_documents_recursive,clean_text,compute_hash
from app.ingestion.chunking import semantic_chunk
from app.ingestion.dedup import deduplicate
from app.settings import collection, embedder

# =========================================================
# INGEST FOLDER
# =========================================================
def ingest_folder(folder):
    docs = load_documents_recursive(folder)

    total_chunks = 0
    inserted = 0
    skipped = 0

    for path, content, _hash in docs:
        result = ingest_text_content(content, source=path)
        total_chunks += result["chunks_total"]
        inserted += result["chunks_inserted"]
        skipped += result["chunks_skipped_duplicates"]

    return {
        "files": len(docs),
        "chunks_total": total_chunks,
        "chunks_inserted": inserted,
        "chunks_skipped_duplicates": skipped
    }

def ingest_text_content(text: str, source: str = "text_input", embed_batch: int = 32, add_batch: int = 128):
    # Ingesta um texto: chunking -> dedup em lote -> embedding em lote (GPU) -> insercao em lote.
    chunks = semantic_chunk(text)
    chunks_total = len(chunks)

    kept_idx, kept_text, kept_hash = [], [], []
    for i, chunk in enumerate(chunks):
        c = clean_text(chunk)
        if not c:
            continue
        kept_idx.append(i)
        kept_text.append(c)
        kept_hash.append(compute_hash(c))

    # Remove hashes duplicados dentro do mesmo documento. Sem isto, um chunk
    # repetido dentro do proprio arquivo gera "DuplicateIDError" no get/add.
    _seen = set()
    _u_idx, _u_text, _u_hash = [], [], []
    for _i in range(len(kept_text)):
        _h = kept_hash[_i]
        if _h in _seen:
            continue
        _seen.add(_h)
        _u_idx.append(kept_idx[_i])
        _u_text.append(kept_text[_i])
        _u_hash.append(_h)
    kept_idx, kept_text, kept_hash = _u_idx, _u_text, _u_hash

    if not kept_text:
        return {"chunks_total": chunks_total, "chunks_inserted": 0, "chunks_skipped_duplicates": 0}

    # Dedup em lote: consulta ids em blocos de 500 para nao estourar as variaveis do SQLite.
    existing = set()
    for b in range(0, len(kept_hash), 500):
        res = collection.get(ids=kept_hash[b:b + 500], include=[])
        existing.update(res.get("ids") or [])

    new_pos = [j for j in range(len(kept_text)) if kept_hash[j] not in existing]
    skipped = len(kept_text) - len(new_pos)
    if not new_pos:
        return {"chunks_total": chunks_total, "chunks_inserted": 0, "chunks_skipped_duplicates": skipped}

    new_chunks = [kept_text[j] for j in new_pos]
    new_ids = [kept_hash[j] for j in new_pos]
    new_cidx = [kept_idx[j] for j in new_pos]

    # Embedding em lote (usa o device do embedder; GPU quando disponivel).
    # Se a GPU estiver sem memoria (OOM), libera o cache e refaz forcando CPU,
    # para nao abortar o arquivo inteiro.
    try:
        embeddings = embedder.encode(
            new_chunks,
            batch_size=embed_batch,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as _e:
        _msg = str(_e).lower()
        if "out of memory" in _msg or "cuda" in _msg:
            try:
                import torch as _t
                if _t.cuda.is_available():
                    _t.cuda.empty_cache()
            except Exception:
                pass
            embeddings = embedder.encode(
                new_chunks,
                batch_size=16,
                device="cpu",
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            raise

    # Insercao em lote no Chroma.
    inserted = 0
    n = len(new_chunks)
    for b in range(0, n, add_batch):
        e = min(b + add_batch, n)
        collection.add(
            documents=new_chunks[b:e],
            embeddings=embeddings[b:e],
            metadatas=[{"source": source, "chunk_index": new_cidx[k], "hash": new_ids[k]} for k in range(b, e)],
            ids=new_ids[b:e],
        )
        inserted += e - b

    return {"chunks_total": chunks_total, "chunks_inserted": inserted, "chunks_skipped_duplicates": skipped}

def exists_in_chroma(hash_id: str) -> bool:
    """
    Verifica se um documento com esse hash já existe no Chroma.
    """
    results = collection.get(
        ids=[hash_id],
        include=[]
    )

    return len(results["ids"]) > 0

# =========================================================
# INGEST FOLDER
# =========================================================
def ingest_folder_old(folder):
    docs = load_documents_recursive(folder)

    all_chunks = []
    for path, content in docs:
        chunks = semantic_chunk(content)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{path}_{i}",
                "text": chunk,
                "metadata": {"source": path, "chunk": i}
            })

    # extrai textos
    texts = [c["text"] for c in all_chunks]

    # embed antes da deduplicação final
    embeddings = embedder.encode(
        texts,
        device="cpu",
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # deduplica textos + embeddings juntos
    texts, embeddings = deduplicate(texts, embeddings)

    # insere no Chroma
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": "ingest"} for _ in texts],
        ids=[f"doc_{i}" for i in range(len(texts))]
    )

    return {
        "files": len(docs),
        "chunks": len(all_chunks),
        "unique_chunks": len(texts)
    }

# =========================================================
# INGEST TEXT
# =========================================================
def ingest_text(text: str):
    # 1. Chunking semântico
    chunks = semantic_chunk(text)

    # 2. Criar estrutura igual à usada no ingest_folder
    all_chunks = []
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "id": f"text_{i}",
            "text": chunk,
            "metadata": {"source": "text_input", "chunk": i}
        })

    # 3. Extrair textos
    texts = [c["text"] for c in all_chunks]

    # 4. Gerar embeddings
    embeddings = embedder.encode(
        texts,
        device="cpu",
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # 5. Deduplicar textos + embeddings
    texts, embeddings = deduplicate(texts, embeddings)

    # 6. Inserir no Chroma
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": "text_input"} for _ in texts],
        ids=[f"text_{i}" for i in range(len(texts))]
    )

    return {
        "chunks": len(all_chunks),
        "unique_chunks": len(texts)
    }
