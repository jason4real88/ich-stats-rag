"""Download the guidance PDFs listed in sources.yaml into data/raw/.

Usage: python -m ichrag.download [--force]
"""

from __future__ import annotations

import argparse
import ssl
import sys
import urllib.request

from pypdf import PdfReader

from .config import RAW_DIR, load_sources

USER_AGENT = "Mozilla/5.0 (compatible; ichrag/0.1; document indexing for a research project)"


def _ssl_context() -> ssl.SSLContext:
    """Use the operating system's trust store when `truststore` is installed (fixes python.org builds on macOS)."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def download(url: str, dest) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{url} did not return a PDF (got {data[:20]!r})")
    dest.write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for doc in load_sources():
        dest = RAW_DIR / f"{doc['id']}.pdf"
        if dest.exists() and not args.force:
            print(f"skip   {doc['id']} (already downloaded)")
            continue
        try:
            download(doc["url"], dest)
            pages = len(PdfReader(dest).pages)
            print(f"ok     {doc['id']}: {pages} pages, {dest.stat().st_size / 1e6:.1f} MB")
        except Exception as exc:  # noqa: BLE001 - report and continue with the other documents
            failed += 1
            print(f"FAILED {doc['id']}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
