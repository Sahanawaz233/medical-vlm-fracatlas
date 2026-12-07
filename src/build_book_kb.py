#!/usr/bin/env python3
"""
FracAtlas Open-Access Orthopedic Book Downloader & RAG Indexer
==============================================================
Fetches peer-reviewed / CC-licensed open-access medical & anatomy references from:
  - OpenStax Anatomy and Physiology 2e (CC-BY 4.0 Open Textbook)
  - Wikimedia / Wikipedia Medical Encyclopedia API (CC-BY-SA 4.0)

Also indexes any user-provided .txt, .md, or .pdf files placed inside data/books/.
Outputs structured searchable chunks to data/processed/book_index.json.
"""

import os
import re
import json
import math
import time
import argparse
from pathlib import Path
from html.parser import HTMLParser

import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "books"
OPEN_ACCESS_DIR = BOOKS_DIR / "open_access"
INDEX_PATH = PROJECT_DIR / "data" / "processed" / "book_index.json"

OPENSTAX_PAGES = [
    ("6-2-bone-classification", "OpenStax A&P 2e: 6.2 Bone Classification"),
    ("6-3-bone-structure", "OpenStax A&P 2e: 6.3 Bone Structure"),
    ("6-4-bone-formation-and-development", "OpenStax A&P 2e: 6.4 Bone Formation & Growth"),
    ("6-5-fractures-bone-repair", "OpenStax A&P 2e: 6.5 Fractures & Bone Repair"),
    ("6-6-exercise-nutrition-hormones-and-bone-tissue", "OpenStax A&P 2e: 6.6 Nutrition & Bone Healing"),
    ("8-2-bones-of-the-upper-limb", "OpenStax A&P 2e: 8.2 Bones of the Upper Limb"),
    ("8-4-bones-of-the-lower-limb", "OpenStax A&P 2e: 8.4 Bones of the Lower Limb"),
    ("9-1-classification-of-joints", "OpenStax A&P 2e: 9.1 Classification of Joints"),
    ("9-4-synovial-joints", "OpenStax A&P 2e: 9.4 Synovial Joints"),
]

ORTHOPEDIC_TOPICS = [
    ("Distal radius fracture", "Orthopedic Reference: Distal Radius Fractures"),
    ("Colles' fracture", "Orthopedic Reference: Colles Fracture"),
    ("Smith's fracture", "Orthopedic Reference: Smith Fracture"),
    ("Forearm fracture", "Orthopedic Reference: Forearm Fractures"),
    ("Scaphoid fracture", "Orthopedic Reference: Scaphoid Fracture"),
    ("Salter–Harris fracture", "Orthopedic Reference: Salter-Harris Pediatric Fractures"),
    ("Greenstick fracture", "Orthopedic Reference: Greenstick & Pediatric Fractures"),
    ("Humerus fracture", "Orthopedic Reference: Humerus Fractures"),
    ("Olecranon fracture", "Orthopedic Reference: Olecranon & Elbow Fractures"),
    ("Metacarpal fracture", "Orthopedic Reference: Metacarpal & Hand Fractures"),
    ("Ankle fracture", "Orthopedic Reference: Ankle Fractures"),
    ("Bone healing", "Orthopedic Reference: Bone Healing & Fracture Repair"),
    ("Orthopedic cast", "Orthopedic Reference: Orthopedic Casts & Immobilization"),
    ("Internal fixation", "Orthopedic Reference: Internal Fixation (ORIF & Hardware)"),
]

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "will", "into", "such",
    "these", "those", "which", "when", "where", "what", "who", "how", "more",
    "most", "than", "then", "also", "been", "being", "its", "their", "they",
    "about", "over", "under", "between", "through", "during", "after", "before",
    "often", "usually", "typically", "including", "used", "using", "based",
}


class CleanTextExtractor(HTMLParser):
    """Lightweight HTML-to-structured-text extractor using Python stdlib."""

    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "svg"}
    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "dt", "dd", "div", "section"}
    HEADING_TAGS = {"h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.chunks = []
        self.current = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t in self.HEADING_TAGS or t in self.BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        self._flush(is_heading=(t in self.HEADING_TAGS))

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.current.append(data)

    def _flush(self, is_heading=False):
        txt = re.sub(r'\s+', ' ', "".join(self.current)).strip()
        self.current = []
        if len(txt) < 3:
            return
        if is_heading:
            self.chunks.append(f"\n## {txt}\n")
        else:
            self.chunks.append(txt)

    def get_text(self):
        self._flush()
        raw = "\n".join(self.chunks)
        return re.sub(r'\n{3,}', '\n\n', raw).strip()


def extract_openstax_text(html_str):
    """Extract main textbook prose from an OpenStax chapter page."""
    main_match = re.search(r'<main[^>]*>(.*?)</main>', html_str, re.S | re.I)
    body = main_match.group(1) if main_match else html_str
    body = re.split(r'<h[23][^>]*>\s*(?:Chapter Review|Interactive Link|Review Questions|Critical Thinking)\b', body, maxsplit=1, flags=re.I)[0]
    parser = CleanTextExtractor()
    parser.feed(body)
    text = parser.get_text()
    lines = [
        ln.strip() for ln in text.splitlines()
        if not any(skip in ln.lower() for skip in [
            "openstax", "creative commons", "access for free at", "skip to content"
        ])
    ]
    return re.sub(r'\n{3,}', '\n\n', "\n".join(lines)).strip()


def clean_mediawiki_extract(raw_text):
    """Format MediaWiki plaintext extract with ## Section headings and drop bibliography."""
    # Stop before References / See also / External links
    raw_text = re.split(r'\n==\s*(?:References|See also|External links|Further reading)\s*==', raw_text, maxsplit=1, flags=re.I)[0]
    lines = []
    for ln in raw_text.splitlines():
        s = ln.strip()
        if not s:
            lines.append("")
            continue
        m = re.match(r'^={2,4}\s*(.+?)\s*={2,4}$', s)
        if m:
            lines.append(f"\n## {m.group(1)}")
        else:
            lines.append(s)
    return re.sub(r'\n{3,}', '\n\n', "\n".join(lines)).strip()


def download_open_access_books(force=False):
    """Download OpenStax textbook chapters and MediaWiki orthopedic clinical references."""
    OPEN_ACCESS_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "FracAtlas-Academic-Medical-VLM/1.0 (Educational Research)"}
    downloaded = 0

    for slug, title in OPENSTAX_PAGES:
        out_file = OPEN_ACCESS_DIR / f"openstax_{slug}.txt"
        if out_file.exists() and out_file.stat().st_size > 1000 and not force:
            continue
        url = f"https://openstax.org/books/anatomy-and-physiology-2e/pages/{slug}"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            text = extract_openstax_text(resp.text)
            if len(text) > 400:
                header = f"SOURCE: {title}\nURL: {url}\nLICENSE: OpenStax CC-BY 4.0\n\n"
                out_file.write_text(header + text, encoding="utf-8")
                downloaded += 1
                print(f"  [Fetched] {slug} -> {len(text):,} chars")
            time.sleep(0.25)
        except Exception as e:
            print(f"  [Warn] Failed fetching {slug}: {e}")

    for page_title, source_label in ORTHOPEDIC_TOPICS:
        safe_slug = re.sub(r'[^a-z0-9]+', '_', page_title.lower()).strip('_')
        out_file = OPEN_ACCESS_DIR / f"ortho_{safe_slug}.txt"
        if out_file.exists() and out_file.stat().st_size > 800 and not force:
            continue
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "redirects": 1,
                    "titles": page_title,
                    "format": "json",
                },
                headers=headers,
                timeout=20,
            )
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            extract = ""
            resolved_title = page_title
            for p in pages.values():
                if p.get("extract"):
                    extract = clean_mediawiki_extract(p["extract"])
                    resolved_title = p.get("title", page_title)
                    break
            if len(extract) > 300:
                url = f"https://en.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}"
                header = f"SOURCE: {source_label}\nURL: {url}\nLICENSE: CC-BY-SA 4.0\n\n"
                out_file.write_text(header + extract, encoding="utf-8")
                downloaded += 1
                print(f"  [Fetched] {page_title} -> {len(extract):,} chars")
            time.sleep(1.2)
        except Exception as e:
            print(f"  [Warn] Failed fetching {page_title}: {e}")

    return downloaded


def read_pdf_text(pdf_path):
    """Read text from user-supplied PDF if pypdf or PyMuPDF is available."""
    try:
        import pypdf
        reader = pypdf.PdfReader(str(pdf_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        pass
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        return "\n\n".join(page.get_text() for page in doc)
    except ImportError:
        print(f"  [Notice] Skipping PDF {pdf_path.name} (install `pypdf` to index local PDFs).")
        return ""


def chunk_book_text(text, source_name, url=""):
    """Split book text into ~450-750 character section-aware passages."""
    lines = text.splitlines()
    current_section = "Overview"
    paragraphs = []
    buf = []

    for ln in lines:
        s = ln.strip()
        if s.startswith("SOURCE:") or s.startswith("URL:") or s.startswith("LICENSE:"):
            continue
        if s.startswith("## "):
            if buf:
                paragraphs.append((current_section, " ".join(buf)))
                buf = []
            current_section = s[3:].strip()[:80]
        elif not s:
            if buf:
                paragraphs.append((current_section, " ".join(buf)))
                buf = []
        else:
            if len(s) >= 25:
                buf.append(s)

    if buf:
        paragraphs.append((current_section, " ".join(buf)))

    chunks = []
    acc_sec = "Overview"
    acc_text = ""
    for sec, para in paragraphs:
        if len(para) < 40:
            continue
        if sec != acc_sec and acc_text:
            chunks.append({"source": source_name, "section": acc_sec, "url": url, "text": acc_text.strip()})
            acc_text = ""
        acc_sec = sec
        if len(acc_text) + len(para) + 1 <= 680:
            acc_text = (acc_text + " " + para).strip()
        else:
            if acc_text:
                chunks.append({"source": source_name, "section": acc_sec, "url": url, "text": acc_text.strip()})
            acc_text = para[:750]
    if acc_text:
        chunks.append({"source": source_name, "section": acc_sec, "url": url, "text": acc_text.strip()})

    return chunks


def tokenize(text):
    return [t for t in re.findall(r'[a-z]{2,}', (text or "").lower()) if t not in STOPWORDS]


def build_index(force_download=False):
    """Download open-access chapters, scan data/books/, and save BM25-ready book_index.json."""
    print("[Book KB] Fetching open-access orthopedic & anatomy references...")
    fetched = download_open_access_books(force=force_download)
    print(f"[Book KB] Newly fetched chapters: {fetched}")

    all_chunks = []

    # 1. Include curated patient-guidance & terminology KB first
    curated_kb = PROJECT_DIR / "src" / "orthopedic_kb.json"
    if curated_kb.exists():
        with open(curated_kb, "r", encoding="utf-8") as f:
            for item in json.load(f):
                all_chunks.append({
                    "source": "FracAtlas Clinical Orthopedic Reference",
                    "section": item.get("title", "Clinical Guidance"),
                    "url": "",
                    "keywords": item.get("keywords", []),
                    "text": item.get("content", ""),
                    "is_curated": True,
                })

    # 2. Index all .txt, .md, and .pdf files in data/books/
    if BOOKS_DIR.exists():
        for file_path in sorted(BOOKS_DIR.rglob("*")):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext in (".txt", ".md"):
                raw = file_path.read_text(encoding="utf-8", errors="ignore")
            elif ext == ".pdf":
                raw = read_pdf_text(file_path)
            else:
                continue

            if not raw.strip():
                continue

            src_match = re.search(r'^SOURCE:\s*(.+)$', raw, re.M)
            url_match = re.search(r'^URL:\s*(.+)$', raw, re.M)
            source_name = src_match.group(1).strip() if src_match else file_path.stem.replace("_", " ").title()
            url = url_match.group(1).strip() if url_match else ""

            file_chunks = chunk_book_text(raw, source_name, url)
            all_chunks.extend(file_chunks)
            print(f"  [Indexed] {file_path.name}: {len(file_chunks)} passages")

    # Precompute BM25 IDF weights across chunks
    doc_freq = {}
    for ch in all_chunks:
        tokens = tokenize(f"{ch.get('source', '')} {ch.get('section', '')} {ch.get('text', '')} {' '.join(ch.get('keywords', []))}")
        ch["tokens"] = tokens
        for tok in set(tokens):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    n_docs = max(1, len(all_chunks))
    idf = {tok: round(math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0), 4) for tok, df in doc_freq.items()}

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_chunks": len(all_chunks),
            "idf": idf,
            "chunks": all_chunks,
        }, f, ensure_ascii=False)

    print(f"[Book KB] Saved searchable textbook index ({len(all_chunks)} passages) -> {INDEX_PATH}")
    return len(all_chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Open-Access Orthopedic Book RAG Index")
    parser.add_argument("--force", action="store_true", help="Re-download all open-access chapters")
    args = parser.parse_args()
    build_index(force_download=args.force)
