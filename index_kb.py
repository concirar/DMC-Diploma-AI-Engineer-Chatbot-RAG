"""
index_kb.py — Indexa todos los documentos Markdown en ChromaDB
===============================================================
Soporta las 3 fases: fase1/, fase2/ (pdfs/, excel/, docs/), fase3/
Usa sentence-transformers (all-MiniLM-L6-v2) como embedding model.
Incremental: solo indexa documentos nuevos o modificados (control por hash MD5).

FIX v2: el campo 'fase' en los metadatos ahora siempre refleja la fase
raíz (fase1, fase2 o fase3), sin importar la subcarpeta del documento.

Uso:
    python index_kb.py        # indexa todo lo nuevo/modificado
    python index_kb.py --full # re-indexa TODOS los documentos desde cero
"""
import os
import sys
import json
import hashlib
import argparse
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

# Importar configuración central
from config import (
    BASE_DIR as PROJECT_DIR,
    RAG_CHROMA_DIR, RAG_EMBED_MODEL, RAG_COLLECTION,
    RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP,
)

KB_DIR = PROJECT_DIR / "rag_kb"
RAG_CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def chunk_text(text: str, size: int = RAG_CHUNK_SIZE, overlap: int = RAG_CHUNK_OVERLAP) -> list[str]:
    """Divide texto en chunks respetando párrafos, con solapamiento."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) < size:
            current += para + "\n\n"
        else:
            if current:
                chunks.append(current.strip())
            if len(para) > size:
                for i in range(0, len(para), size - overlap):
                    chunks.append(para[i:i + size])
            else:
                current = para + "\n\n"
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text[:size]]


def file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def get_fase(md_path: Path) -> str:
    """
    Extrae la fase raíz (fase1, fase2, fase3) de la ruta del documento.
    FIX: fase2/docs/archivo.md → 'fase2' (no 'docs')
    """
    try:
        parts = md_path.relative_to(KB_DIR).parts
        for part in parts:
            if part.startswith("fase"):
                return part
    except Exception:
        pass
    return "unknown"


def main(full_reindex: bool = False):
    print("=" * 65)
    print("  INDEXADOR RAG — ChromaDB")
    print(f"  Embedding: {RAG_EMBED_MODEL}")
    print(f"  Coleccion: {RAG_COLLECTION}")
    print(f"  DB path:   {RAG_CHROMA_DIR}")
    print("=" * 65)

    client = chromadb.PersistentClient(path=str(RAG_CHROMA_DIR))

    print(f"\n[1/4] Cargando embedding model ({RAG_EMBED_MODEL})...")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=RAG_EMBED_MODEL
    )
    print("      OK")

    collection = client.get_or_create_collection(
        name=RAG_COLLECTION,
        embedding_function=ef,
        metadata={"description": "Credit scoring knowledge base — Polish Companies Bankruptcy"},
    )

    if full_reindex:
        print(f"\n      Re-indexado completo — limpiando coleccion existente...")
        client.delete_collection(RAG_COLLECTION)
        collection = client.create_collection(
            name=RAG_COLLECTION,
            embedding_function=ef,
            metadata={"description": "Credit scoring knowledge base — Polish Companies Bankruptcy"},
        )
        indexed = {}
        print("      OK coleccion limpia")
    else:
        print(f"\n[2/4] Coleccion '{RAG_COLLECTION}': {collection.count()} chunks existentes")
        hash_file = KB_DIR / "_indexed_hashes.json"
        indexed   = json.loads(hash_file.read_text(encoding="utf-8")) if hash_file.exists() else {}

    # Recopilar todos los Markdown
    md_files = sorted(KB_DIR.rglob("*.md"))
    print(f"\n[3/4] Documentos Markdown encontrados: {len(md_files)}")

    new_docs = skipped = errors = 0
    ids, texts, metas = [], [], []

    for md_path in md_files:
        rel = str(md_path.relative_to(KB_DIR))
        h   = file_hash(md_path)

        if not full_reindex and indexed.get(rel) == h:
            skipped += 1
            continue

        try:
            content = md_path.read_text(encoding="utf-8")
            title   = next(
                (l.lstrip("# ").strip() for l in content.splitlines() if l.startswith("#")),
                rel
            )
            # FIX: fase correcta siempre (fase1/fase2/fase3), no subcarpeta
            fase = get_fase(md_path)

            chunks = chunk_text(content)
            for ci, chunk in enumerate(chunks):
                doc_id = f"{rel.replace(os.sep,'/')}::chunk{ci}"
                ids.append(doc_id)
                texts.append(chunk)
                metas.append({
                    "source":       rel.replace(os.sep, "/"),
                    "title":        title[:100],
                    "fase":         fase,
                    "chunk_idx":    ci,
                    "total_chunks": len(chunks),
                })

            indexed[rel] = h
            new_docs += 1

        except Exception as e:
            print(f"      ERROR en {rel}: {e}")
            errors += 1

    if ids:
        print(f"\n      Indexando {len(ids)} chunks de {new_docs} documentos nuevos...")
        batch = 50
        for i in range(0, len(ids), batch):
            collection.upsert(
                ids=ids[i:i + batch],
                documents=texts[i:i + batch],
                metadatas=metas[i:i + batch],
            )
            print(f"      Lote {i//batch + 1}/{(len(ids)-1)//batch + 1} indexado")
    else:
        print(f"\n      No hay documentos nuevos para indexar")

    # Guardar hashes
    hash_file = KB_DIR / "_indexed_hashes.json"
    hash_file.write_text(json.dumps(indexed, indent=2, ensure_ascii=False), encoding="utf-8")

    total = collection.count()
    print(f"\n[4/4] Verificacion de la coleccion...")
    print(f"\n{'='*65}")
    print(f"  INDEXADO COMPLETADO")
    print(f"{'='*65}")
    print(f"  Total chunks en ChromaDB: {total}")
    print(f"  Documentos nuevos:        {new_docs}")
    print(f"  Documentos sin cambios:   {skipped}")
    print(f"  Errores:                  {errors}")

    # Test de retrieval con fases correctas
    print(f"\n  TEST DE RECUPERACION (verificacion de metadatos):")
    test_queries = [
        ("empresa con alto endeudamiento y baja liquidez",         "fase1"),
        ("NBP Poland corporate sector financial ratios",           "fase2"),
        ("caso real quiebra RadioShack Chesapeake EDGAR",          "fase3"),
    ]
    for q, expected_fase in test_queries:
        try:
            res = collection.query(query_texts=[q], n_results=2)
            found_fase = [m["fase"] for m in res["metadatas"][0]]
            ok = "OK" if expected_fase in found_fase else "--"
            title = res["metadatas"][0][0]["title"][:45] if res["metadatas"][0] else "?"
            sys.stdout.buffer.write(
                f"  [{ok}] Fase esperada={expected_fase} | Got={found_fase[0]} | {title}\n".encode("utf-8")
            )
        except Exception as e:
            sys.stdout.buffer.write(f"  [ERROR] {e}\n".encode())

    print(f"\n  Siguiente paso: streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="Re-indexar todo desde cero (limpia la coleccion)")
    args = parser.parse_args()
    main(full_reindex=args.full)
