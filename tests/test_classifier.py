from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import EmailClassifier
from src.config_loader import load_config


class TestClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.classifier = EmailClassifier(self.config)

    def test_standard_finance_classification(self) -> None:
        res = self.classifier.classify(
            subject="Invoice INV-500 Payment Due $8,400.00",
            sender="ap@vendor.com",
            body="Please process wire transfer remittance for accounts payable invoice.",
            use_llm=False,
        )
        self.assertEqual(res["folder"], "Finance")
        self.assertGreaterEqual(res["confidence"], self.classifier.threshold)
        self.assertFalse(res["needs_review"])

    def test_yaml_custom_legal_category(self) -> None:
        res = self.classifier.classify(
            subject="Mutual NDA Contract - DocuSign Signature Required",
            sender="legal@partner.com",
            body="Please review liability clause and indemnification terms and sign the NDA.",
            use_llm=False,
        )
        self.assertEqual(res["folder"], "Legal")
        self.assertFalse(res["needs_review"])

    def test_dynamic_custom_category_without_code_changes(self) -> None:
        custom_config = {
            "classification": {
                "confidence_threshold": 0.55,
                "needs_review_folder": "Needs review",
                "categories": [
                    {
                        "name": "Security",
                        "description": "Phishing alerts, vulnerability reports, penetration testing and firewall audits",
                    },
                    {
                        "name": "Finance",
                        "description": "Invoices, payments and budgets",
                    },
                ],
            },
            "llm": {"provider": "rule_based"},
        }
        cls = EmailClassifier(custom_config)
        res = cls.classify(
            subject="Urgent vulnerability report and firewall audit",
            sender="soc@company.com",
            body="Please review the latest penetration testing and phishing alerts.",
            use_llm=False,
        )
        self.assertEqual(res["predicted_category"], "Security")

    def test_ambiguous_email_routes_to_needs_review(self) -> None:
        res = self.classifier.classify(
            subject="Quick chat tomorrow?",
            sender="friend@company.com",
            body="Let us catch up around 3pm near the coffee machine.",
            use_llm=False,
        )
        self.assertEqual(res["folder"], "Needs review")
        self.assertTrue(res["needs_review"])


if __name__ == "__main__":
    unittest.main()
