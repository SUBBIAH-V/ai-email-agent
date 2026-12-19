from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.database import EmailDatabase
from src.search_agent import EmailSearchAgent


class TestSearchAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = EmailDatabase(Path(self.tmpdir.name) / "test.db")
        self.config = load_config()
        self.agent = EmailSearchAgent(self.db, self.config)

        recent_date = (datetime.utcnow() - timedelta(days=12)).strftime("%Y-%m-%dT10:00:00")
        old_date = (datetime.utcnow() - timedelta(days=120)).strftime("%Y-%m-%dT10:00:00")

        samples = [
            {
                "message_id": "<s1@test>",
                "subject": "Invoice INV-1001 Payment Due $12,400.00",
                "sender": "Finance <finance@company.com>",
                "sender_email": "finance@company.com",
                "recipient": "Apex Logistics <billing@apexlogistics.com>",
                "recipient_email": "billing@apexlogistics.com",
                "date_iso": recent_date,
                "body": "Please process invoice INV-1001 for $12,400.00.",
                "attachments_text": "",
                "amounts": [12400.0],
                "folder": "Finance",
                "predicted_category": "Finance",
                "confidence": 0.92,
                "needs_review": False,
            },
            {
                "message_id": "<s2@test>",
                "subject": "Invoice INV-1002 Small Fee $450.00",
                "sender": "Finance <finance@company.com>",
                "sender_email": "finance@company.com",
                "recipient": "Other Co <other@co.com>",
                "recipient_email": "other@co.com",
                "date_iso": recent_date,
                "body": "Small invoice INV-1002 totaling $450.00.",
                "attachments_text": "",
                "amounts": [450.0],
                "folder": "Finance",
                "predicted_category": "Finance",
                "confidence": 0.90,
                "needs_review": False,
            },
            {
                "message_id": "<s3@test>",
                "subject": "Purchase Order PO-2026-888 Dispatch",
                "sender": "Operations <ops@company.com>",
                "sender_email": "ops@company.com",
                "recipient": "Apex Logistics <billing@apexlogistics.com>",
                "recipient_email": "billing@apexlogistics.com",
                "date_iso": recent_date,
                "body": "Logistics update for warehouse team.",
                "attachments_text": "[Attachment: po.pdf] Purchase Order PO-2026-888 delayed delivery at hub.",
                "amounts": [8200.0],
                "folder": "Operations",
                "predicted_category": "Operations",
                "confidence": 0.91,
                "needs_review": False,
            },
            {
                "message_id": "<s4@test>",
                "subject": "Vendor Complaint: Delayed Delivery",
                "sender": "Supplier <supplier@vendor.com>",
                "sender_email": "supplier@vendor.com",
                "recipient": "Procurement <vendors@company.com>",
                "recipient_email": "vendors@company.com",
                "date_iso": old_date,
                "body": "Formal vendor complaint about delayed delivery on batch 42.",
                "attachments_text": "",
                "amounts": [],
                "folder": "Vendors",
                "predicted_category": "Vendors",
                "confidence": 0.88,
                "needs_review": False,
            },
            {
                "message_id": "<s5@test>",
                "subject": "Mutual NDA Contract - Signature Needed",
                "sender": "Legal <legal@company.com>",
                "sender_email": "legal@company.com",
                "recipient": "Counsel <counsel@partner.com>",
                "recipient_email": "counsel@partner.com",
                "date_iso": recent_date,
                "body": "Please sign the attached non-disclosure agreement via DocuSign.",
                "attachments_text": "[Attachment: nda.pdf] Pending signature for Mutual NDA contract.",
                "amounts": [],
                "folder": "Legal",
                "predicted_category": "Legal",
                "confidence": 0.94,
                "needs_review": False,
            },
        ]

        for item in samples:
            att = (
                [{"filename": "att.pdf", "file_ext": ".pdf", "size_bytes": 100, "extracted_text": item["attachments_text"]}]
                if item["attachments_text"]
                else []
            )
            self.db.upsert_email(item, att)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_invoices_above_5000(self) -> None:
        res = self.agent.search("Invoices above 5,000")["results"]
        self.assertTrue(len(res) >= 1)
        self.assertTrue(all(r["max_amount"] > 5000 for r in res))
        self.assertIn("INV-1001", res[0]["subject"])

    def test_vendor_complaint_delayed_delivery(self) -> None:
        res = self.agent.search("Vendor complains about delayed delivery")["results"]
        self.assertTrue(len(res) >= 1)
        self.assertIn("Complaint", res[0]["subject"])

    def test_purchase_orders_in_attachments_last_month(self) -> None:
        res = self.agent.search("Purchase orders mentioned in attachments last month")["results"]
        self.assertTrue(len(res) >= 1)
        self.assertIn("PO-2026-888", res[0]["subject"])

    def test_finance_and_operations_same_vendor(self) -> None:
        res = self.agent.search("Finance and operations sent to same vendor")["results"]
        self.assertEqual(len(res), 2)
        recipients = {r["recipient"] for r in res}
        self.assertEqual(len(recipients), 1)

    def test_contracts_or_ndas_needing_signature(self) -> None:
        res = self.agent.search("Contracts or NDAs needing signature")["results"]
        self.assertTrue(len(res) >= 1)
        self.assertEqual(res[0]["folder"], "Legal")


if __name__ == "__main__":
    unittest.main()
