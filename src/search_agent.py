from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database import EmailDatabase

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "at", "by", "with",
    "from", "about", "above", "over", "under", "below", "more", "than", "less", "me",
    "find", "show", "get", "list", "all", "email", "emails", "mentioned", "last",
    "month", "week", "year", "sent", "same", "needing", "need", "needs", "related",
    "that", "are", "is", "was", "were", "have", "has", "any", "attachments", "attachment",
}

AMOUNT_FILTER_ABOVE = re.compile(
    r"(?:above|over|greater than|more than|exceeding|>=?)\s*\$?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
AMOUNT_FILTER_BELOW = re.compile(
    r"(?:below|under|less than|<=?)\s*\$?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass
class ParsedQuery:
    raw_query: str
    keywords: List[str] = field(default_factory=list)
    min_amount: Optional[float] = None
    max_amount: Optional[float] = None
    date_after: Optional[str] = None
    date_before: Optional[str] = None
    require_attachment: bool = False
    folder_hints: List[str] = field(default_factory=list)
    shared_vendor_folders: List[str] = field(default_factory=list)


def parse_natural_query(
    query: str,
    known_folders: List[str],
    now: Optional[datetime] = None,
) -> ParsedQuery:
    """Parse structured filters (amounts, dates, attachments, folders, shared vendor) from NL query."""
    now = now or datetime.utcnow()
    q_low = (query or "").lower()
    pq = ParsedQuery(raw_query=query)

    above_match = AMOUNT_FILTER_ABOVE.search(query)
    if above_match:
        pq.min_amount = float(above_match.group(1).replace(",", ""))

    below_match = AMOUNT_FILTER_BELOW.search(query)
    if below_match:
        pq.max_amount = float(below_match.group(1).replace(",", ""))

    if "last month" in q_low or "past month" in q_low:
        pq.date_after = (now - timedelta(days=45)).strftime("%Y-%m-%d")
        pq.date_before = now.strftime("%Y-%m-%d")
    elif "last week" in q_low or "past week" in q_low:
        pq.date_after = (now - timedelta(days=10)).strftime("%Y-%m-%d")
        pq.date_before = now.strftime("%Y-%m-%d")
    elif "this year" in q_low or "last year" in q_low:
        pq.date_after = (now - timedelta(days=365)).strftime("%Y-%m-%d")

    if "attachment" in q_low or "attached" in q_low or "pdf" in q_low or "csv" in q_low or "xlsx" in q_low:
        pq.require_attachment = True

    for folder in known_folders:
        f_low = folder.lower()
        if f_low == "needs review":
            continue
        if re.search(rf"\b{re.escape(f_low)}\b", q_low):
            pq.folder_hints.append(folder)

    if ("same vendor" in q_low or "same recipient" in q_low or "same supplier" in q_low) and len(pq.folder_hints) >= 2:
        pq.shared_vendor_folders = list(pq.folder_hints)

    # Extract search tokens
    tokens = re.findall(r"[a-z0-9]+", q_low)
    keywords = [t for t in tokens if len(t) > 2 and t not in STOPWORDS and not t.isdigit()]

    # Light domain synonym expansion for common NL phrasing
    synonyms: List[str] = []
    if "invoice" in keywords or "invoices" in keywords:
        synonyms.extend(["invoice", "amount", "payment"])
    if "nda" in keywords or "ndas" in keywords:
        synonyms.extend(["nda", "non-disclosure", "agreement"])
    if "signature" in keywords or "sign" in keywords:
        synonyms.extend(["signature", "sign", "docusign"])
    if "delay" in keywords or "delayed" in keywords:
        synonyms.extend(["delayed", "delay", "late"])
    if "complain" in keywords or "complains" in keywords or "complaint" in keywords:
        synonyms.extend(["complaint", "complain", "unacceptable", "issue"])
    if "purchase" in keywords or "orders" in keywords or "order" in keywords:
        synonyms.extend(["purchase", "order", "po"])

    pq.keywords = list(dict.fromkeys(keywords + synonyms))
    return pq


class EmailSearchAgent:
    """Hybrid search agent combining SQLite FTS5 BM25, TF-IDF semantic similarity, and structured filters."""

    def __init__(self, db: EmailDatabase, config: Dict[str, Any]) -> None:
        self.db = db
        self.config = config
        search_cfg = config.get("search", {})
        self.top_k = int(search_cfg.get("top_k", 5))
        self.bm25_weight = float(search_cfg.get("bm25_weight", 0.55))
        self.semantic_weight = float(search_cfg.get("semantic_weight", 0.45))
        self.max_snippet_chars = int(search_cfg.get("max_snippet_chars", 260))

    def search(self, query: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        top_k = top_k or self.top_k
        emails = self.db.fetch_all_for_search()
        if not emails or not (query or "").strip():
            return {"query": query, "parsed": None, "results": []}

        known_folders = sorted({e["folder"] for e in emails if e.get("folder")})
        pq = parse_natural_query(query, known_folders)

        # 1. SQLite FTS5 BM25 scores
        fts_query = " OR ".join(f'"{tok}"*' for tok in pq.keywords[:12])
        bm25_scores = self.db.fts_search(fts_query, limit=100) if fts_query else {}

        # 2. Semantic similarity via TF-IDF n-gram cosine similarity
        docs = [
            f"{e['subject']} {e['sender']} {e['recipient']} {e['folder']} {e['body']} {e['attachments_text']}"
            for e in emails
        ]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        try:
            doc_matrix = vectorizer.fit_transform(docs)
            query_text = " ".join(pq.keywords) if pq.keywords else query
            q_vec = vectorizer.transform([query_text])
            cos_scores = cosine_similarity(q_vec, doc_matrix).flatten()
        except ValueError:
            cos_scores = np.zeros(len(emails))

        # 3. Cross-department shared vendor detection
        shared_vendor_ids = (
            self.db.find_shared_vendor_emails(pq.shared_vendor_folders)
            if pq.shared_vendor_folders
            else set()
        )

        scored_results: List[Dict[str, Any]] = []
        for idx, email_item in enumerate(emails):
            eid = int(email_item["id"])
            max_amt = email_item.get("max_amount")
            date_part = (email_item.get("date_iso") or "")[:10]
            reasons: List[str] = []

            # Hard structured filters
            if pq.min_amount is not None:
                if max_amt is None or max_amt <= pq.min_amount:
                    continue
                reasons.append(f"Extracted amount ${max_amt:,.2f} > ${pq.min_amount:,.0f}")

            if pq.max_amount is not None:
                if max_amt is None or max_amt >= pq.max_amount:
                    continue
                reasons.append(f"Extracted amount ${max_amt:,.2f} < ${pq.max_amount:,.0f}")

            if pq.require_attachment:
                if int(email_item.get("attachment_count", 0)) < 1:
                    continue
                reasons.append("Has extracted attachment content")

            if pq.date_after and date_part and date_part < pq.date_after:
                continue
            if pq.date_before and date_part and date_part > pq.date_before:
                continue
            if pq.date_after and date_part:
                reasons.append(f"Date {date_part} within requested window")

            if pq.shared_vendor_folders:
                if eid not in shared_vendor_ids:
                    continue
                reasons.append(
                    f"Same recipient ({email_item.get('recipient_email')}) contacted by "
                    + " & ".join(pq.shared_vendor_folders)
                )

            bm25 = bm25_scores.get(eid, 0.0)
            sem = float(cos_scores[idx]) if idx < len(cos_scores) else 0.0

            # Soft folder hint boost when not doing a strict shared-vendor query
            folder_boost = 0.0
            if pq.folder_hints and not pq.shared_vendor_folders:
                if email_item.get("folder") in pq.folder_hints:
                    folder_boost = 0.12
                    reasons.append(f"In folder {email_item.get('folder')}")

            combined_score = (self.bm25_weight * bm25) + (self.semantic_weight * sem) + folder_boost

            # If query only had structured filters (e.g. "invoices above 5000") still allow matches
            if combined_score <= 0.01 and not (pq.min_amount or pq.max_amount or pq.shared_vendor_folders):
                continue

            snippet, matched_in, matched_terms = self._build_snippet(email_item, pq.keywords)
            if matched_terms:
                reasons.append(f"Matched {', '.join(matched_terms[:4])} in {matched_in}")
            if bm25 > 0.2:
                reasons.append("High FTS5 full-text relevance")
            elif sem > 0.12:
                reasons.append("High semantic similarity")

            why_matched = "; ".join(dict.fromkeys(reasons)) if reasons else "Matched query terms"

            scored_results.append(
                {
                    "id": eid,
                    "subject": email_item["subject"],
                    "sender": email_item["sender"],
                    "recipient": email_item["recipient"],
                    "date_iso": email_item["date_iso"],
                    "folder": email_item["folder"],
                    "confidence": email_item["confidence"],
                    "attachment_count": email_item["attachment_count"],
                    "max_amount": max_amt,
                    "score": round(combined_score, 4),
                    "bm25_score": round(bm25, 4),
                    "semantic_score": round(sem, 4),
                    "snippet": snippet,
                    "why_matched": why_matched,
                }
            )

        scored_results.sort(key=lambda r: (r["score"], r.get("date_iso", "")), reverse=True)
        return {
            "query": query,
            "parsed": {
                "keywords": pq.keywords,
                "min_amount": pq.min_amount,
                "max_amount": pq.max_amount,
                "date_after": pq.date_after,
                "date_before": pq.date_before,
                "require_attachment": pq.require_attachment,
                "folder_hints": pq.folder_hints,
                "shared_vendor_folders": pq.shared_vendor_folders,
            },
            "results": scored_results[:top_k],
        }

    def _build_snippet(
        self,
        email_item: Dict[str, Any],
        keywords: List[str],
    ) -> Tuple[str, str, List[str]]:
        sources = [
            ("attachment", email_item.get("attachments_text", "")),
            ("body", email_item.get("body", "")),
            ("subject", email_item.get("subject", "")),
        ]

        best_source = "body"
        best_text = email_item.get("body", "") or email_item.get("subject", "")
        matched_terms: List[str] = []
        first_pos = 0

        for label, text in sources:
            if not text:
                continue
            low = text.lower()
            hits = [kw for kw in keywords if kw in low]
            if hits:
                # Prefer attachment snippet when query matched attachment text
                matched_terms = list(dict.fromkeys(hits))
                best_source = label
                best_text = text
                first_pos = low.find(hits[0])
                break

        cleaned = re.sub(r"\s+", " ", best_text).strip()
        if len(cleaned) <= self.max_snippet_chars:
            return cleaned, best_source, matched_terms

        start = max(0, first_pos - 60)
        end = min(len(cleaned), start + self.max_snippet_chars)
        snippet = cleaned[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(cleaned):
            snippet = snippet + "..."
        return snippet, best_source, matched_terms
