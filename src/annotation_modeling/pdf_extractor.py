"""
pdf_extractor.py
════════════════
Download a PDF from a URL and extract structured text (title, abstract, body,
full_text) using PyMuPDF (fitz).

Abstract detection uses a two-stage heuristic:
  1. Look for a section header matching /abstract/ followed by dense text.
  2. Fall back to the first large paragraph after the title lines.

The full_text field always contains the complete raw extracted text, which is
what gets passed to the hybrid extractor for numeric/date slot extraction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import fitz  # PyMuPDF
import httpx


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class PDFContent:
    title: str | None
    abstract: str | None
    body: str
    full_text: str


# ── Download ──────────────────────────────────────────────────────────────────

def download_pdf(url: str, timeout: float = 30.0) -> bytes:
    """Download a PDF from url, following redirects."""
    headers = {
        "User-Agent": "SenseAnnotation/3.0 (research paper annotation; contact ebenco94@gmail.com)",
        "Accept": "application/pdf,*/*",
    }
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.content


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_raw_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[str] = []
    for page in doc:
        pages.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages)


def _extract_abstract(text: str) -> str | None:
    # Stage 1: explicit "Abstract" section header
    m = re.search(
        r"(?:^|\n)\s*abstract\s*\n(.*?)(?=\n\s*(?:introduction|background|keywords|1[\.\s]|2[\.\s])\s*\n|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        candidate = m.group(1).strip()
        if 100 <= len(candidate) <= 5000:
            return candidate

    # Stage 2: first dense paragraph after title lines
    lines = text.strip().split("\n")
    body_start = "\n".join(lines[min(3, len(lines)):])
    m = re.search(
        r"([A-Z][^.!?]{50,}(?:[.!?]\s+[A-Z][^.!?]{20,}){3,})",
        body_start[:4000],
    )
    if m:
        candidate = m.group(1).strip()
        if len(candidate) >= 200:
            return candidate

    return None


def _extract_title(text: str) -> str | None:
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 20:
            return line
    return None


# ── Main extraction entry point ────────────────────────────────────────────────

def extract_content(pdf_bytes: bytes) -> PDFContent:
    """Parse PDF bytes into structured PDFContent."""
    raw = _extract_raw_text(pdf_bytes)

    title = _extract_title(raw)
    abstract = _extract_abstract(raw)

    if abstract:
        pos = raw.find(abstract)
        body = raw[pos + len(abstract):].strip() if pos != -1 else raw
    else:
        body = raw

    return PDFContent(title=title, abstract=abstract, body=body, full_text=raw)


def fetch_and_extract(url: str, timeout: float = 30.0) -> PDFContent:
    """Download a PDF and return its structured text in one call."""
    pdf_bytes = download_pdf(url, timeout=timeout)
    return extract_content(pdf_bytes)
