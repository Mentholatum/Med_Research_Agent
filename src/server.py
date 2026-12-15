"""FastAPI + SSE 流式后端服务，支持 Web 界面交互与模式对比。"""

import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import load_config
from src.graph_agent import ResearchAgentRunner
from src.rag import LiteratureIndex

app = FastAPI(title="MedResearch Agentic RAG API")

_runner: ResearchAgentRunner | None = None


def get_runner() -> ResearchAgentRunner:
    global _runner
    if _runner is None:
        cfg = load_config()
        index = LiteratureIndex.from_json(cfg.data_path)
        _runner = ResearchAgentRunner(cfg, index)
    return _runner


class ChatRequest(BaseModel):
    query: str
    mode: Literal["naive", "hybrid", "agentic"] = "agentic"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE (Server-Sent Events) 流式接口：实时推送 LangGraph 节点进度与最终带引用结果。"""
    runner = get_runner()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_event(ev: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")

    async def worker() -> None:
        try:
            result = await asyncio.to_thread(runner.run, req.query, req.mode, on_event)
            payload = {"type": "final", "result": asdict(result)}
            await queue.put(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")
        except Exception as exc:
            err = {"type": "error", "message": str(exc)}
            await queue.put(f"data: {json.dumps(err, ensure_ascii=False)}\n\n")
        finally:
            await queue.put(None)

    asyncio.create_task(worker())

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(event_generator(), media_type="text/event-stream")


static_dir = Path("static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home() -> FileResponse:
    return FileResponse("static/index.html")
