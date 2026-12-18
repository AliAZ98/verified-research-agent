"""Web UI entry point, also used by Hugging Face Spaces (`app_file: app.py`).

    python app.py              # http://127.0.0.1:7871
    python app.py --port 7880
    python app.py --share      # temporary public link; this also turns on public mode (see docs/security.md)

On a Space (SPACE_ID is set) public mode is switched on automatically, the UI listens on 0.0.0.0:7860 and the default
model is the Hugging Face Inference model from the original First_agent_template Space (needs an HF_TOKEN secret).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from interfaces.gradio_app import launch  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Research agent web UI")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    args = parser.parse_args()
    if args.share:
        import os

        os.environ.setdefault("AGENT_PUBLIC_MODE", "true")  # a shared link is public: refuse risky tools
    launch(port=args.port, share=args.share)
