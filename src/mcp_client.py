"""MCP 客户端调用示例：通过 stdio 子进程拉起 mcp_server 并调用文献检索工具。"""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """连接本地 MCP Server 并执行指定工具。"""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n".join(texts)


async def list_mcp_tools() -> list[str]:
    """列出 MCP Server 暴露的所有工具名称。"""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            resp = await session.list_tools()
            return [t.name for t in resp.tools]


if __name__ == "__main__":
    tools = asyncio.run(list_mcp_tools())
    print("已发现 MCP 工具：", tools)
    out = asyncio.run(call_mcp_tool("search_arxiv", {"query": "prostate MRI segmentation", "max_results": 2}))
    print("arXiv 检索示例输出：\n", out)
