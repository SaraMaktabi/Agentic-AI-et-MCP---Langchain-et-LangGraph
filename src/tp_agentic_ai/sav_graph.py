"""Partie D : orchestrateur LangGraph et deux agents specialises SAV."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tp_agentic_ai.config import DATA_DIR, mcp_url
from tp_agentic_ai.knowledge import format_sources, search_manuals


class SAVState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    image_ref: str | None
    category: Literal["documentation", "garantie"]
    selected_agent: Literal["agent_documentaire", "agent_garantie"]
    final_answer: str


def _question(state: SAVState) -> str:
    if state.get("question"):
        return state["question"]
    return str(state["messages"][-1].content)


def _extract_image_ref(text: str) -> str | None:
    match = re.search(r"\bimg_[a-z0-9_]+\b", text, flags=re.IGNORECASE)
    return match.group(0) if match else None


def orchestrator(state: SAVState) -> SAVState:
    """Route une demande exclusive ou constate que la reponse finale est disponible."""
    if state.get("final_answer"):
        return {}
    question = _question(state)
    warranty_markers = ("garantie", "numero de serie", "numéro de série", "sous garantie")
    category: Literal["documentation", "garantie"] = (
        "garantie" if any(marker in question.lower() for marker in warranty_markers) else "documentation"
    )
    agent = "agent_garantie" if category == "garantie" else "agent_documentaire"
    return {
        "question": question,
        "image_ref": state.get("image_ref") or _extract_image_ref(question),
        "category": category,
        "selected_agent": agent,
    }


def route_request(state: SAVState) -> str:
    if state.get("final_answer"):
        return "finish"
    return state["selected_agent"]


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Consulte le registre local des garanties en lecture seule."""
    registry = json.loads((DATA_DIR / "warranties.json").read_text(encoding="utf-8"))
    serial = numero_serie.strip().upper()
    record = registry.get(serial)
    if not record:
        return f"Numero de serie {serial} introuvable dans le registre."
    status = "encore sous garantie" if record["status"] == "active" else "hors garantie"
    return (
        f"{record['product']} ({serial}) est {status}. Achat : {record['purchase_date']}; "
        f"fin de garantie : {record['warranty_end']}."
    )


def warranty_agent(state: SAVState) -> SAVState:
    match = re.search(r"\b[A-Z]{2,}[A-Z0-9]*-\d{4,}\b", state["question"].upper())
    if not match:
        answer = "Veuillez fournir un numero de serie, par exemple PX200-0042."
    else:
        answer = consulter_garantie.invoke({"numero_serie": match.group(0)})
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


async def _remote_rag(question: str, image_ref: str | None) -> str:
    """Appelle exclusivement le tool rag_multimodal decouvert sur le serveur MCP."""
    from langchain.mcp import MCPAdapter

    async with MCPAdapter(mcp_url()) as adapter:
        tools = await adapter.list_tools()
        rag_tool = next(tool for tool in tools if tool.name.endswith("rag_multimodal"))
        result = await rag_tool.ainvoke({"question": question, "image_ref": image_ref})
        if isinstance(result, list):
            texts = [block.get("text", "") for block in result if isinstance(block, dict)]
            return "\n".join(text for text in texts if text)
        return str(result)


async def documentation_agent(state: SAVState) -> SAVState:
    try:
        answer = await _remote_rag(state["question"], state.get("image_ref"))
    except Exception as exc:  # noqa: BLE001 - le repli couvre transport et protocole MCP
        # Repli local utile pour Studio/tests lorsque le serveur MCP n'est pas lance.
        documents = search_manuals(state["question"], state.get("image_ref"), k=3)
        if documents:
            answer = (
                f"{documents[0]['text']}\n\nSources :\n{format_sources(documents)}"
                f"\n\n[Mode local : serveur MCP indisponible ({type(exc).__name__})]"
            )
        else:
            answer = "Aucune information pertinente n'a ete trouvee dans les manuels."
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


builder = StateGraph(SAVState)
builder.add_node("orchestrateur", orchestrator)
builder.add_node("agent_documentaire", documentation_agent)
builder.add_node("agent_garantie", warranty_agent)
builder.add_edge(START, "orchestrateur")
builder.add_conditional_edges(
    "orchestrateur",
    route_request,
    {
        "agent_documentaire": "agent_documentaire",
        "agent_garantie": "agent_garantie",
        "finish": END,
    },
)
builder.add_edge("agent_documentaire", "orchestrateur")
builder.add_edge("agent_garantie", "orchestrateur")
graph = builder.compile()


async def run(question: str, image_ref: str | None = None) -> SAVState:
    return await graph.ainvoke(
        {"messages": [{"role": "user", "content": question}], "image_ref": image_ref}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur SAV LangGraph")
    parser.add_argument("question", nargs="*", default=["PX200-0042 est-elle sous garantie ?"])
    parser.add_argument("--image-ref")
    args = parser.parse_args()
    result = asyncio.run(run(" ".join(args.question), args.image_ref))
    print(f"Categorie : {result['category']}")
    print(f"Agent : {result['selected_agent']}")
    print(result["final_answer"])


if __name__ == "__main__":
    main()
