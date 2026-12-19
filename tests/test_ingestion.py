from __future__ import annotations

import sys
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_dataset import build_csv_bytes, build_minimal_pdf, build_xlsx_bytes
from src.ingestion import extract_amounts, parse_email_message


class TestIngestionAndAttachments(unittest.TestCase):
    def test_extract_amounts(self) -> None:
        text = "Invoice INV-101 total $7,850.00 due immediately. Prior fee: USD 420.50."
        amounts = extract_amounts(text)
        self.assertIn(7850.0, amounts)
        self.assertIn(420.5, amounts)

    def test_parse_eml_with_pdf_csv_xlsx_attachments(self) -> None:
        msg = EmailMessage()
        msg["Message-ID"] = "<test-ingest-001@example.com>"
        msg["Subject"] = "Q4 Invoice and Shipment Package"
        msg["From"] = "Billing <billing@vendor.com>"
        msg["To"] = "Finance <ap@company.com>"
        msg["Date"] = "Mon, 15 Dec 2026 10:00:00 +0000"
        msg.set_content("Please review attached invoice and shipment manifest totaling $9,500.00.")

        pdf_bytes = build_minimal_pdf(["TAX INVOICE INV-999", "Grand Total: $9,500.00"])
        csv_bytes = build_csv_bytes(["PO", "Status"], [["PO-2026-999", "Delayed"]])
        xlsx_bytes = build_xlsx_bytes("Summary", ["Item", "Cost"], [["Server", "9500"]])

        msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename="inv.pdf")
        msg.add_attachment(csv_bytes, maintype="text", subtype="csv", filename="po.csv")
        msg.add_attachment(
            xlsx_bytes,
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="summary.xlsx",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            record, attachments = parse_email_message(msg, Path(tmpdir), source_file="test.eml")

        self.assertEqual(len(attachments), 3)
        self.assertEqual(record["sender_email"], "billing@vendor.com")
        self.assertIn(9500.0, record["amounts"])
        self.assertIn("INV-999", record["attachments_text"])
        self.assertIn("PO-2026-999", record["attachments_text"])
        self.assertIn("Server", record["attachments_text"])


if __name__ == "__main__":
    unittest.main()
