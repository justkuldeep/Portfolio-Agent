"""Export only public portfolio content for the independently hosted React app."""
import argparse
import json
from pathlib import Path

from app.chunker import load_chunks
from app.config import BASE_DIR
from app.rag import FEATURED


def export(directory: Path):
    chunks = load_chunks(BASE_DIR / "data" / "kuldeep_portfolio_knowledge_base_v2.md")
    records = {
        c.id: dict(title=c.title, text=c.body, project=c.metadata["project"],
                   summary=c.metadata["summary"])
        for c in chunks
    }
    if not all(records[key]["summary"] for key in FEATURED):
        raise ValueError("Each featured project needs a summary")
    snapshot = {"featured": FEATURED, "records": records}
    target = directory / "novaPreview.json"
    target.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(records)} sections to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
