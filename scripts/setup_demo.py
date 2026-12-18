"""Download the demo paper (nnU-Net, arXiv 1809.10486) and index workspace/demo into the 'demo' knowledge-base
collection, so the RAG examples, the evaluation set and the live tests can run.

    python scripts/setup_demo.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from core import http
    from rag.retriever import get_knowledge_base

    pdf = ROOT / "workspace" / "demo" / "paper.pdf"
    if not pdf.exists():
        print("Downloading arXiv 1809.10486 ...")
        pdf.write_bytes(http.request("GET", "https://arxiv.org/pdf/1809.10486", cache_ttl=0).content)
    report = get_knowledge_base().add(str(pdf.parent), "demo")
    print(f"Collection 'demo': added {report['added']}, unchanged {report['unchanged']}, failed {report['failed']}")
    for note in report["notes"]:
        print("Note:", note)


if __name__ == "__main__":
    main()
