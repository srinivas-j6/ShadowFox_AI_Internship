import io
import re
from pypdf import PdfReader
from app.schemas import DocumentChunk


def parse_document(filename: str, raw_bytes: bytes) -> list[tuple[str, str]]:
    """
    Parses PDF, TXT, or Markdown bytes into (section_label, text) pairs.
    """
    if not raw_bytes:
        raise ValueError(f"File '{filename}' is empty.")

    lower_name = filename.lower()
    sections: list[tuple[str, str]] = []

    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((f"Page {page_num}", text))
    elif lower_name.endswith(".md"):
        decoded = raw_bytes.decode("utf-8", errors="ignore").strip()
        md_blocks = re.split(r"(?=^#{1,3}\s+)", decoded, flags=re.MULTILINE)
        for idx, block in enumerate(md_blocks, start=1):
            cleaned_block = block.strip()
            if cleaned_block:
                first_line = cleaned_block.splitlines()[0].lstrip("#").strip()[:50]
                sections.append((f"Section {idx}: {first_line}", cleaned_block))
    elif lower_name.endswith(".txt"):
        decoded = raw_bytes.decode("utf-8", errors="ignore").strip()
        if decoded:
            sections.append(("Full Text", decoded))
    else:
        raise ValueError(f"Unsupported file format for '{filename}'. Allowed: .pdf, .txt, .md")

    total_chars = sum(len(s[1].strip()) for s in sections)
    if total_chars < 30:
        raise ValueError(
            f"Insufficient extractable text in '{filename}'. Ensure it contains selectable text."
        )
    return sections


def create_chunks(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Creates structured, overlapping DocumentChunk models from parsed sections."""
    ext = filename.rsplit(".", 1)[-1].lower()
    sections = parse_document(filename, raw_bytes)
    chunks: list[DocumentChunk] = []
    chunk_counter = 1

    for section_label, section_text in sections:
        start = 0
        length = len(section_text)
        while start < length:
            end = min(start + chunk_size, length)
            slice_text = section_text[start:end].strip()
            if slice_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{filename}::chunk-{chunk_counter}",
                        source=filename,
                        file_type=ext,
                        page_or_section=section_label,
                        text=slice_text,
                    )
                )
                chunk_counter += 1
            if end == length:
                break
            start += max(1, chunk_size - overlap)

    return chunks
