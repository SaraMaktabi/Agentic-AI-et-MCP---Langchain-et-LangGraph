"""Partie C : serveur MCP Streamable HTTP exposant exactement deux tools."""

from __future__ import annotations

import argparse

from fastmcp import FastMCP

from tp_agentic_ai.agentic_rag import graph as rag_graph
from tp_agentic_ai.knowledge import format_sources, search_manuals

mcp = FastMCP("Serveur SAV - TP Agentic AI")


@mcp.tool
def rechercher_manuel(question: str, image_ref: str | None = None) -> str:
    """Recherche des passages et figures pertinents dans les manuels SAV."""
    documents = search_manuals(question, image_ref=image_ref, k=3)
    return format_sources(documents) if documents else "Aucun passage pertinent trouve."


@mcp.tool
async def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Repond a une question SAV a partir des textes et figures des manuels."""
    result = await rag_graph.ainvoke(
        {"messages": [{"role": "user", "content": question}], "image_ref": image_ref},
    )
    return result["final_answer"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Serveur MCP SAV")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
