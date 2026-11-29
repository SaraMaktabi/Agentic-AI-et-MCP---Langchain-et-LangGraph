"""Agent LangChain consommant le serveur MCP via Streamable HTTP."""

from __future__ import annotations

import argparse
import asyncio

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

from tp_agentic_ai.config import mcp_url, model_name


async def ask_mcp_agent(question: str) -> str:
    """Decouvre les tools distants et laisse l'agent choisir lequel appeler."""
    async with MCPAdapter(mcp_url()) as adapter:
        tools = await adapter.list_tools()
        agent = create_agent(
            model=f"openai:{model_name()}",
            tools=tools,
            system_prompt=(
                "Tu es un agent SAV. Utilise obligatoirement les tools MCP pour les questions "
                "documentaires et conserve les citations renvoyees par le serveur."
            ),
        )
        result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
        return str(result["messages"][-1].content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Client agent MCP")
    parser.add_argument("question", nargs="*", default=["Que signifie le voyant du PX-200 ?"])
    args = parser.parse_args()
    print(asyncio.run(ask_mcp_agent(" ".join(args.question))))


if __name__ == "__main__":
    main()
