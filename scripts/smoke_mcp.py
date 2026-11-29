"""Test manuel rapide du transport MCP, sans appel a un LLM."""

from __future__ import annotations

import asyncio

from langchain.mcp import MCPAdapter

from tp_agentic_ai.config import mcp_url


async def main() -> None:
    async with MCPAdapter(mcp_url()) as adapter:
        tools = await adapter.list_tools()
        print("Tools:", ", ".join(tool.name for tool in tools))
        rag = next(tool for tool in tools if tool.name.endswith("rag_multimodal"))
        answer = await rag.ainvoke(
            {"question": "Que signifie le voyant du PX-200 ?", "image_ref": "img_px200_01"}
        )
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
