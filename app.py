"""Entry point for Hugging Face Spaces (Gradio SDK, ZeroGPU): runs the FastAPI app on port 7860."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

# ZeroGPU only starts a Space that has at least one @spaces.GPU function.
# We do not need a GPU (embeddings run on CPU), so this is only a placeholder.
try:
    import spaces

    @spaces.GPU
    def _gpu_probe():
        return "ok"
except ImportError:          # running locally: the `spaces` package is not installed
    pass

import uvicorn
from api import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))