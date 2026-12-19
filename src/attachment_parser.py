from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict

import pandas as pd


MAX_EXTRACTED_CHARS = 30000


def parse_attachment_bytes(filename: str, payload: bytes, content_type: str = "") -> Dict[str, Any]:
    """Extract plain text from PDF, CSV, XLSX, TXT, or JSON attachment bytes."""
    ext = Path(filename).suffix.lower()
    result: Dict[str, Any] = {
        "filename": filename,
        "content_type": content_type,
        "file_ext": ext,
        "size_bytes": len(payload),
        "extracted_text": "",
        "parse_status": "ok",
        "parse_error": "",
    }

    if not payload:
        result["parse_status"] = "empty"
        return result

    try:
        if ext == ".pdf":
            result["extracted_text"] = _extract_pdf(payload)
        elif ext == ".csv":
            result["extracted_text"] = _extract_csv(payload)
        elif ext in (".xlsx", ".xls"):
            result["extracted_text"] = _extract_xlsx(payload)
        elif ext in (".txt", ".md", ".log", ".json"):
            result["extracted_text"] = payload.decode("utf-8", errors="replace")
        else:
            result["parse_status"] = "unsupported"
            result["parse_error"] = f"Unsupported attachment type: {ext or 'unknown'}"
    except Exception as exc:
        result["parse_status"] = "error"
        result["parse_error"] = str(exc)

    if len(result["extracted_text"]) > MAX_EXTRACTED_CHARS:
        result["extracted_text"] = result["extracted_text"][:MAX_EXTRACTED_CHARS]

    return result


def parse_attachment_file(file_path: str | Path) -> Dict[str, Any]:
    path = Path(file_path)
    payload = path.read_bytes()
    parsed = parse_attachment_bytes(path.name, payload)
    parsed["file_path"] = str(path)
    return parsed


def _extract_pdf(payload: bytes) -> str:
    """Primary PDF extractor using PyMuPDF (fitz), with PyPDF2 fallback if unavailable."""
    try:
        import fitz  # PyMuPDF

        parts = []
        with fitz.open(stream=payload, filetype="pdf") as doc:
            for page in doc:
                text = page.get_text("text")
                if text:
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    except ImportError:
        pass

    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(payload))
        parts = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text:
                parts.append(text.strip())
        return "\n".join(parts).strip()
    except ImportError as exc:
        raise RuntimeError("Install PyMuPDF (pymupdf) to extract PDF attachments.") from exc


def _extract_csv(payload: bytes) -> str:
    df = pd.read_csv(io.BytesIO(payload), dtype=str).fillna("")
    lines = [f"Columns: {', '.join(str(c) for c in df.columns)}"]
    for _, row in df.head(200).iterrows():
        pairs = [f"{col}: {row[col]}" for col in df.columns if str(row[col]).strip()]
        if pairs:
            lines.append(" | ".join(pairs))
    return "\n".join(lines)


def _extract_xlsx(payload: bytes) -> str:
    excel_file = pd.ExcelFile(io.BytesIO(payload))
    sections = []
    for sheet_name in excel_file.sheet_names:
        df = excel_file.parse(sheet_name, dtype=str).fillna("")
        lines = [f"Sheet: {sheet_name}", f"Columns: {', '.join(str(c) for c in df.columns)}"]
        for _, row in df.head(200).iterrows():
            pairs = [f"{col}: {row[col]}" for col in df.columns if str(row[col]).strip()]
            if pairs:
                lines.append(" | ".join(pairs))
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
