import sys

import chromadb
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import SentenceTransformer

from config import settings


def retrieve(
    collection,
    embedder: SentenceTransformer,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """Embed the query and return the top-k most similar chunks from ChromaDB."""
    count = collection.count()
    if not count:
        return []

    query_vector = embedder.encode(query).tolist()
    hits = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            **metadata,
            "chunk_text": document,
            "score": round(1 - distance, 4),
        }
        for document, metadata, distance in zip(
            hits["documents"][0],
            hits["metadatas"][0],
            hits["distances"][0],
        )
    ]


def build_context(retrieved_chunks: list[dict]) -> str:
    """Build a context string from retrieved chunks."""
    return "\n\n---\n\n".join(
        f"[Source {index}]\n{chunk['chunk_text']}"
        for index, chunk in enumerate(retrieved_chunks, 1)
    )


def rag(query: str, top_k: int = 5, client=None, embedder=None):
    """Retrieve relevant KSN documentation and generate a grounded answer."""
    if embedder is None:
        embedder = SentenceTransformer(settings.embedding_model)

    if client is None:
        chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
        client = chroma_client.get_collection(settings.collection_name)

    chunks = retrieve(client, embedder, query, top_k=top_k)
    if not chunks:
        return (
            "I couldn't find specific information about that in the KSN product documentation.",
            "",
        )

    context = build_context(chunks)
    system_prompt = (
        "You are a helpful KSN product information assistant.\n"
        "Answer using ONLY the context provided. If it does not contain enough information, say so.\n"
        "Name the product or section when referencing specific information.\n"
        "Keep responses brief and conversational for voice calls, usually one or two sentences.\n"
        "Preserve engineering units and distinguish examples from guarantees."
    )
    user_message = f"Context:\n{context}\n\nQuestion: {query}"
    llm = ChatGoogleGenerativeAI(model=settings.google_model, temperature=0.2)
    response = llm.invoke(
        [("system", system_prompt), ("user", user_message)]
    )
    return response.content, context


def main():
    """CLI interface for testing RAG independently."""
    query = " ".join(sys.argv[1:]) or "What is the KSN Durammo Deep Anode System?"
    print(f"Question: {query}\n")
    print("Generating answer...\n")

    answer, context = rag(query)
    print(f"ANSWER:\n{answer}")
    print(f"\n{'=' * 60}")
    print(f"\nSOURCES:\n{context}")


if __name__ == "__main__":
    main()
