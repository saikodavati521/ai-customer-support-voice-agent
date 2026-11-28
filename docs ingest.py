import json
from pathlib import Path

import chromadb
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HierarchicalChunker
from sentence_transformers import SentenceTransformer

from config import settings


def load_document(source: str):
    """
    Parse a document using Docling. Accepts a local file path or URL.

    Returns:
        Docling document object with structure metadata
    """
    print(f"  Parsing: {source}")
    converter = DocumentConverter()
    result = converter.convert(source)
    return result.document


def convert_chunk(doc_chunk) -> dict:
    """
    Convert a Docling DocChunk into a plain dictionary.
    Preserves headings as a breadcrumb trail prepended to content.
    """
    headings = doc_chunk.meta.headings or []
    content = doc_chunk.text.strip()
    breadcrumb = " > ".join(headings)
    chunk_text = f"{breadcrumb}\n\n{content}" if breadcrumb else content

    return {
        "headings": headings,
        "content": content,
        "chunk_text": chunk_text,
    }


def ingest_documents(docs_dir: str) -> None:
    """
    Ingestion pipeline:
    1. Scan docs_dir for PDF files
    2. Parse each with Docling
    3. Chunk hierarchically
    4. Generate embeddings
    5. Index in ChromaDB
    """
    docs_path = Path(docs_dir)
    pdf_files = sorted(docs_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in '{docs_dir}'. Add PDFs and try again.")
        return

    print(f"\nFound {len(pdf_files)} PDF(s) in '{docs_dir}':")
    for f in pdf_files:
        print(f"  - {f.name}")

    # Step 1: Parse and chunk all documents
    print("\n--- Step 1: Parsing & Chunking ---")
    all_chunks = []

    for pdf_path in pdf_files:
        try:
            doc = load_document(str(pdf_path))
            chunker = HierarchicalChunker(max_characters=settings.chunk_size)
            doc_chunks = [convert_chunk(c) for c in chunker.chunk(doc)]
            print(f"  [OK] {pdf_path.name} -> {len(doc_chunks)} chunks")
            all_chunks.extend(doc_chunks)
        except Exception as e:
            print(f"  [FAIL] {pdf_path.name}: {e}")
            continue

    if not all_chunks:
        print("No chunks created. Check your documents and try again.")
        return

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Step 2: Generate embeddings
    print("\n--- Step 2: Generating Embeddings ---")
    embedder = SentenceTransformer(settings.embedding_model)
    chunk_texts = [c["chunk_text"] for c in all_chunks]
    embeddings = embedder.encode(chunk_texts, show_progress_bar=True)
    print(f"[OK] Embedding shape: {embeddings.shape}")

    # Step 3: Index in ChromaDB
    print("\n--- Step 3: Indexing in ChromaDB ---")
    client = chromadb.PersistentClient(path=settings.chroma_path)
    existing_collections = {
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    }
    if settings.collection_name in existing_collections:
        client.delete_collection(name=settings.collection_name)

    collection = client.create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[str(idx) for idx in range(len(all_chunks))],
        embeddings=[embedding.tolist() for embedding in embeddings],
        documents=[chunk["chunk_text"] for chunk in all_chunks],
        metadatas=[
            {
                "headings": json.dumps(chunk["headings"]),
                "content": chunk["content"],
            }
            for chunk in all_chunks
        ],
    )

    print(f"[OK] Indexed {collection.count()} points (dim={embedder.get_embedding_dimension()})")
    print("\n[DONE] Ingestion complete. You can now start the voice agent.")


if __name__ == "__main__":
    print("KSN Product Knowledge — Document Ingestion Pipeline")
    print(f"  Docs folder:  {settings.docs_dir}")
    print(f"  Embedding:    {settings.embedding_model}")
    print(f"  ChromaDB path: {settings.chroma_path}")
    print(f"  Collection:   {settings.collection_name}")
    ingest_documents(settings.docs_dir)
