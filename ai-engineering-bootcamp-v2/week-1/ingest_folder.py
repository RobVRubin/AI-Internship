"""Batch ingest: send every .txt and .md file in a folder to POST /ingest.

Usage (Windows PowerShell, from the week-1 folder):
  python ingest_folder.py sample_docs https://rob-ask-endpoint.onrender.com
  python ingest_folder.py C:\\path\\to\\northwind-docs http://127.0.0.1:8000

Each file's name (without extension) becomes its document_id.
"""

import re
import sys
from pathlib import Path

import httpx


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    folder, base_url = Path(sys.argv[1]), sys.argv[2].rstrip("/")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".txt", ".md"})
    if not files:
        print(f"No .txt or .md files in {folder}")
        return 1

    failures = 0
    for path in files:
        document_id = re.sub(r"[^A-Za-z0-9._\-]+", "-", path.stem).strip("-") or "doc"
        payload = {
            "text": path.read_text(encoding="utf-8", errors="replace"),
            "document_id": document_id,
            "source": path.name,
        }
        response = httpx.post(f"{base_url}/ingest", json=payload, timeout=120.0)
        if response.status_code == 200:
            data = response.json()
            print(f"{path.name}: {data['chunks_ingested']} chunks -> {data['vector_store']}")
        else:
            failures += 1
            print(f"{path.name}: HTTP {response.status_code} {response.text[:200]}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
