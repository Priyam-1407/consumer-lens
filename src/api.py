"""FastAPI: POST /ask, GET /health, and the web page at /."""
import os, sys, json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))
from retrieval import Retriever
from generate import answer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
state = {}


@asynccontextmanager
async def lifespan(app):
    state["r"] = Retriever("A3")
    state["r"].search("warm up", k=1)          # load the model once, before the first user
    with open(os.path.join(ROOT, "data", "chunks_A0.json"), encoding="utf-8") as f:
        state["sections"] = {c["section"]: c for c in json.load(f)}
    yield


app = FastAPI(title="ConsumerLens", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["r"].chunks)}


@app.post("/ask")
def ask(body: Ask):
    try:
        out = answer(body.question, state["r"])
    except Exception as e:
        raise HTTPException(502, f"generation failed: {e}")
    out.pop("context", None)                   # only needed by the evaluation judge
    out["sources"] = [
        {"section": s, "title": state["sections"][s]["title"], "text": state["sections"][s]["text"]}
        for s in out["citations"] if s in state["sections"]]
    return out


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))
