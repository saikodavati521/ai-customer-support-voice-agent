import chromadb
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from sentence_transformers import SentenceTransformer

from config import settings
from lc_agent.rag import build_context, retrieve


embedder = SentenceTransformer(settings.embedding_model)
chroma_client = chromadb.PersistentClient(path=settings.chroma_path)

try:
    collection = chroma_client.get_collection(settings.collection_name)
    _count = collection.count()
    print(f"[OK] Connected to '{settings.collection_name}' — {_count} points")
except Exception as exc:
    raise RuntimeError(
        f"Could not open ChromaDB collection '{settings.collection_name}' "
        f"at '{settings.chroma_path}'. Did you run the document ingestion script first?"
    ) from exc


SYSTEM_PROMPT = (
    "You are a friendly, professional voice assistant for KSN product information.\n"
    "Answer using only the supplied product documentation. If it does not contain the answer, say so plainly.\n"
    "Never invent specifications, pricing, availability, or guarantees. Treat example lifetimes and design capacities as illustrative, not guarantees.\n"
    "For installation or safety questions, remind users to follow approved project drawings, manufacturer instructions, and applicable safety procedures.\n"
    "Keep replies brief and conversational, usually one or two sentences. Preserve units for engineering figures."
)

llm = ChatGoogleGenerativeAI(
    model=settings.google_model,
    temperature=0.0,
    thinking_level="low",
    streaming=True,
    max_output_tokens=180,
)


def _message_text(message: HumanMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
    return str(content).strip()


def answer_with_knowledge(state: MessagesState) -> dict[str, list[AIMessage]]:
    """Retrieve relevant PDF passages, then stream a single grounded LLM answer."""
    question = next(
        (message for message in reversed(state["messages"]) if isinstance(message, HumanMessage)),
        None,
    )
    if question is None or not _message_text(question):
        return {"messages": [AIMessage(content="Sorry, I didn't catch that. Could you repeat your question?")]}

    query = _message_text(question)
    chunks = retrieve(collection, embedder, query, top_k=3)
    if not chunks:
        return {"messages": [AIMessage(content="I couldn't find that in the KSN product documentation.")]}

    context = build_context(chunks)
    conversation = [
        message
        for message in state["messages"]
        if not isinstance(message, SystemMessage)
    ]
    response = llm.invoke(
        [
            SystemMessage(content=f"{SYSTEM_PROMPT}\n\nRetrieved documentation:\n{context}"),
            *conversation,
        ]
    )
    return {"messages": [response]}


workflow = StateGraph(MessagesState)
workflow.add_node("answer_with_knowledge", answer_with_knowledge)
workflow.add_edge(START, "answer_with_knowledge")
workflow.add_edge("answer_with_knowledge", END)
ksn_agent = workflow.compile()
