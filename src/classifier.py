from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from src.llm_provider import LLMProvider

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "your", "our",
    "are", "was", "were", "will", "please", "thank", "thanks", "regards", "hi",
    "hello", "dear", "all", "about", "into", "their", "them", "been", "has",
}


def _tokenize(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 2 and t not in STOPWORDS}


class EmailClassifier:
    """YAML-configured email classifier with LLM primary mode and deterministic fallback."""

    def __init__(self, config: Dict[str, Any], llm_provider: Optional[LLMProvider] = None) -> None:
        self.config = config
        cls_cfg = config.get("classification", {})
        self.threshold = float(cls_cfg.get("confidence_threshold", 0.65))
        self.needs_review_folder = str(cls_cfg.get("needs_review_folder", "Needs review"))
        self.categories: List[Dict[str, Any]] = list(cls_cfg.get("categories", []))
        self.llm = llm_provider or LLMProvider(config)

    def classify(
        self,
        subject: str,
        sender: str,
        body: str,
        attachments_text: str = "",
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Return folder assignment, predicted_category, confidence (0-1), source, and reason."""
        if not self.categories:
            return {
                "folder": self.needs_review_folder,
                "predicted_category": "",
                "confidence": 0.0,
                "classifier_source": "none",
                "classification_reason": "No categories configured in config.yaml.",
                "needs_review": True,
            }

        result: Optional[Dict[str, Any]] = None
        if use_llm and self.llm.is_llm_available():
            result = self.llm.classify_email(
                subject=subject,
                sender=sender,
                body=body,
                attachments_text=attachments_text,
                categories=self.categories,
            )

        if result is None:
            result = self._rule_based_classify(subject, sender, body, attachments_text)

        confidence = float(result["confidence"])
        predicted = str(result["category"])
        needs_review = confidence < self.threshold
        final_folder = self.needs_review_folder if needs_review else predicted

        return {
            "folder": final_folder,
            "predicted_category": predicted,
            "confidence": round(confidence, 4),
            "classifier_source": result["source"],
            "classification_reason": result["reason"],
            "needs_review": needs_review,
        }

    def _rule_based_classify(
        self,
        subject: str,
        sender: str,
        body: str,
        attachments_text: str,
    ) -> Dict[str, Any]:
        subject_low = (subject or "").lower()
        sender_low = (sender or "").lower()
        body_low = (body or "").lower()
        att_low = (attachments_text or "").lower()

        scores: List[Dict[str, Any]] = []
        for cat in self.categories:
            name = str(cat["name"])
            desc = str(cat.get("description", ""))
            keywords = [str(k).lower().strip() for k in cat.get("keywords", []) if str(k).strip()]
            # Dynamically derive fallback keywords from category name & description so
            # adding a brand-new YAML category with ONLY name + description still works.
            desc_tokens = _tokenize(f"{name} {desc}")

            raw_score = 0.0
            matched_terms: List[str] = []

            for kw in keywords:
                pattern = re.escape(kw)
                in_subject = bool(re.search(pattern, subject_low))
                in_body = bool(re.search(pattern, body_low))
                in_att = bool(re.search(pattern, att_low))
                in_sender = bool(re.search(pattern, sender_low))

                if in_subject:
                    raw_score += 3.0
                    matched_terms.append(kw)
                elif in_body:
                    raw_score += 1.6
                    matched_terms.append(kw)
                elif in_att:
                    raw_score += 1.2
                    matched_terms.append(kw)
                if in_sender:
                    raw_score += 0.9
                    if kw not in matched_terms:
                        matched_terms.append(kw)

            # Description / category-name token overlap bonus (supports zero-keyword YAML categories)
            email_tokens = _tokenize(f"{subject_low} {body_low} {att_low}")
            for tok in desc_tokens:
                if tok in subject_low:
                    raw_score += 1.4
                    if tok not in matched_terms:
                        matched_terms.append(tok)
                elif tok in email_tokens:
                    raw_score += 0.7
                    if tok not in matched_terms:
                        matched_terms.append(tok)

            scores.append(
                {
                    "name": name,
                    "raw_score": raw_score,
                    "matched_terms": list(dict.fromkeys(matched_terms))[:5],
                }
            )

        scores.sort(key=lambda s: s["raw_score"], reverse=True)
        best = scores[0]
        runner_up = scores[1] if len(scores) > 1 else {"raw_score": 0.0}

        if best["raw_score"] <= 0.0:
            return {
                "category": best["name"],
                "confidence": 0.20,
                "reason": "No strong category keywords matched; routed to Needs review.",
                "source": "rule_based",
            }

        # Calibrated confidence combining absolute evidence strength and margin over runner-up.
        strength = 1.0 - math.exp(-best["raw_score"] / 2.6)
        total_top2 = best["raw_score"] + runner_up["raw_score"]
        margin = best["raw_score"] / total_top2 if total_top2 > 0 else 1.0
        confidence = 0.22 + 0.50 * strength + 0.26 * margin
        confidence = max(0.05, min(0.98, confidence))

        terms_str = ", ".join(best["matched_terms"]) if best["matched_terms"] else "description overlap"
        return {
            "category": best["name"],
            "confidence": confidence,
            "reason": f"Matched {best['name']} signals: {terms_str} (score {best['raw_score']:.1f}).",
            "source": "rule_based",
        }
