"""Hugging Face Space entry point (Gradio SDK, ZeroGPU): ConsumerLens."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gradio as gr
import spaces

from generate import answer
from retrieval import Retriever


@spaces.GPU
def gpu_ping():
    # ZeroGPU needs at least one @spaces.GPU function. Embeddings run on CPU.
    return "ok"


retriever = Retriever("A3")
retriever.search("warm up", 3, 20)

with open(os.path.join(ROOT, "data", "chunks_A0.json"), encoding="utf-8") as f:
    SECTIONS = {int(s["section"]): s for s in json.load(f)}

EXAMPLES = [
    "What is a defect in goods and a deficiency in service?",
    "Mera phone kharab nikla, dukaan wala replace nahi kar raha. Kya kar sakta hoon?",
    "Can a celebrity be punished for a misleading advertisement?",
    "What is the capital of France?",
]


def ask(question):
    question = (question or "").strip()
    if not question:
        return "Type a question first.", ""
    try:
        r = answer(question, retriever)
    except Exception as e:
        return f"The language model call failed ({type(e).__name__}). Try again in a minute.", ""

    text = (r.get("answer") or "").strip()
    if r.get("refused"):
        return "**Not in the Act.** " + text, ""

    sources = []
    for c in r.get("citations", []):
        try:
            sec = SECTIONS.get(int(c))
        except (TypeError, ValueError):
            continue
        if sec:
            sources.append(f"### Section {sec['section']}: {sec['title']}\n{sec['text'][:1500]}")
    return text, "\n\n".join(sources)


with gr.Blocks(title="ConsumerLens") as demo:
    gr.Markdown(
        "# ConsumerLens\n"
        "Answers from the Consumer Protection Act, 2019 (India), with section citations. "
        "English and Hinglish.\n\n"
        "*Not legal advice. Please do not enter personal details.*"
    )
    q = gr.Textbox(label="Your question", lines=2)
    btn = gr.Button("Ask", variant="primary")
    out = gr.Markdown()
    with gr.Accordion("Sources from the Act", open=True):
        src = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=q)

    btn.click(ask, q, [out, src])
    q.submit(ask, q, [out, src])

    hidden = gr.Button(visible=False)
    hidden.click(gpu_ping, None, None, api_name="gpu_ping")

demo.queue(max_size=8).launch()