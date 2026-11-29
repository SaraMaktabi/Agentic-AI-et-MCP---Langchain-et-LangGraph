"""Chatbot RAG agentique realise directement avec les primitives LangGraph."""

from __future__ import annotations

import os
from typing import Annotated, Any, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tp_agentic_ai.config import model_name
from tp_agentic_ai.knowledge import format_sources, search_manuals


class RAGState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    image_ref: str | None
    documents: list[dict[str, Any]]
    relevant: bool
    attempts: int
    final_answer: str


def _last_question(state: RAGState) -> str:
    messages = state.get("messages", [])
    for message in reversed(messages):
        if getattr(message, "type", "") == "human":
            return str(message.content)
    return state.get("question", "")


def retrieve(state: RAGState) -> RAGState:
    question = _last_question(state)
    documents = search_manuals(question, state.get("image_ref"), k=3)
    return {"question": question, "documents": documents}


def grade_documents(state: RAGState) -> RAGState:
    documents = state.get("documents", [])
    best_score = documents[0].get("score", 0) if documents else 0
    return {"relevant": best_score >= 2 or bool(state.get("image_ref"))}


def decide_after_grade(state: RAGState) -> str:
    if state.get("relevant") or state.get("attempts", 0) >= 1:
        return "generate"
    return "rewrite"


def rewrite_question(state: RAGState) -> RAGState:
    """Seconde tentative de recherche, declenchee par le jugement de pertinence."""
    question = state["question"]
    expanded = f"depannage manuel appareil voyant ecran garantie {question}"
    return {"question": expanded, "attempts": state.get("attempts", 0) + 1}


def _offline_answer(state: RAGState) -> str:
    documents = state.get("documents", [])
    if not documents:
        return "Je n'ai trouve aucun passage pertinent dans les manuels disponibles."
    best = documents[0]
    return f"{best['text']}\n\nSource : {best['product']}, p. {best['page']}, {best['figure']}."


def generate(state: RAGState) -> RAGState:
    documents = state.get("documents", [])
    if not os.getenv("OPENAI_API_KEY"):
        answer = _offline_answer(state)
    elif not documents:
        answer = "Je ne peux pas repondre avec les documents disponibles."
    else:
        model = init_chat_model(model_name())
        context = format_sources(documents)
        response = model.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Tu es un technicien SAV. Reponds uniquement avec le contexte, "
                        "donne des etapes prudentes et termine par les sources (produit, page, figure)."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {state['question']}\nReference image: {state.get('image_ref')}\n\n{context}",
                },
            ]
        )
        answer = str(response.content)
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("grade_documents", grade_documents)
builder.add_node("rewrite_question", rewrite_question)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade_documents")
builder.add_conditional_edges(
    "grade_documents", decide_after_grade, {"rewrite": "rewrite_question", "generate": "generate"}
)
builder.add_edge("rewrite_question", "retrieve")
builder.add_edge("generate", END)
graph = builder.compile()


def ask(question: str, image_ref: str | None = None, thread_id: str = "rag-demo") -> str:
    del thread_id  # compatibilite avec les premiers exemples du TP
    result = graph.invoke(
        {"messages": [{"role": "user", "content": question}], "image_ref": image_ref},
    )
    return result["final_answer"]
