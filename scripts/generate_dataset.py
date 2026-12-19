from __future__ import annotations

import csv
import io
import random
import sys
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Allow running directly as `python scripts/generate_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import EmailClassifier
from src.config_loader import load_config
from src.database import EmailDatabase
from src.ingestion import ingest_directory


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_minimal_pdf(lines: List[str]) -> bytes:
    """Create a valid single-page PDF containing selectable text with zero external dependencies."""
    content_ops = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
    for i, line in enumerate(lines):
        safe = _escape_pdf_text(line)
        if i == 0:
            content_ops.append(f"({safe}) Tj")
        else:
            content_ops.append(f"T* ({safe}) Tj")
    content_ops.append("ET")
    stream = "\n".join(content_ops).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def build_csv_bytes(headers: List[str], rows: List[List[str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def build_xlsx_bytes(sheet_name: str, headers: List[str], rows: List[List[str]]) -> bytes:
    df = pd.DataFrame(rows, columns=headers)
    buf = io.BytesIO()
    engine = "openpyxl"
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        engine = "xlsxwriter"
    with pd.ExcelWriter(buf, engine=engine) as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buf.getvalue()


def _make_eml(
    message_id: str,
    subject: str,
    sender: str,
    recipient: str,
    dt: datetime,
    body: str,
    folder_hint: str,
    attachment: Tuple[str, bytes, str, str] | None = None,
) -> EmailMessage:
    msg = EmailMessage()
    msg["Message-ID"] = message_id
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = format_datetime(dt)
    msg["X-Folder-Hint"] = folder_hint
    msg.set_content(body)
    if attachment:
        filename, payload, maintype, subtype = attachment
        msg.add_attachment(payload, maintype=maintype, subtype=subtype, filename=filename)
    return msg


def generate_emails(emails_dir: Path, seed: int = 42) -> Dict[str, int]:
    rng = random.Random(seed)
    emails_dir.mkdir(parents=True, exist_ok=True)
    for old in emails_dir.glob("*.eml"):
        old.unlink()

    now = datetime.now(timezone.utc)
    counts: Dict[str, int] = {}
    idx = 0

    def save(folder_hint: str, subject: str, sender: str, recipient: str, days_ago: int, body: str, attachment=None) -> None:
        nonlocal idx
        idx += 1
        counts[folder_hint] = counts.get(folder_hint, 0) + 1
        dt = now - timedelta(days=days_ago, hours=rng.randint(1, 20), minutes=rng.randint(0, 59))
        msg_id = f"<synthetic-{idx:04d}-{folder_hint.lower().replace(' ', '')}@velozity-demo.local>"
        msg = _make_eml(msg_id, subject, sender, recipient, dt, body, folder_hint, attachment)
        out_path = emails_dir / f"email_{idx:04d}.eml"
        out_path.write_bytes(msg.as_bytes())

    shared_vendors = [
        ("Apex Logistics", "billing@apexlogistics.com"),
        ("Northstar Supply", "accounts@northstarsupply.com"),
        ("Summit Freight", "contact@summitfreight.com"),
    ]

    # 1. Finance (30 emails, 8 attachments)
    for i in range(1, 31):
        amt = rng.choice([1250.00, 3480.50, 5420.00, 7850.00, 9120.75, 12400.00, 18950.00, 24600.00])
        if i <= 3:
            vendor_name, vendor_email = shared_vendors[i - 1]
            recipient = f"{vendor_name} <{vendor_email}>"
        else:
            recipient = f"Finance Team <ap{i}@company.com>"
        inv_no = f"INV-2026-{400 + i}"
        att = None
        if i <= 4:
            att = (
                f"{inv_no}.pdf",
                build_minimal_pdf([
                    f"TAX INVOICE {inv_no}",
                    f"Vendor: Velozity Global Partner {i}",
                    f"Invoice Date: {(now - timedelta(days=i * 2)).strftime('%Y-%m-%d')}",
                    f"Description: Quarterly cloud and logistics settlement",
                    f"Grand Total: ${amt:,.2f}",
                    "Payment Terms: Net 30 Wire Transfer",
                ]),
                "application",
                "pdf",
            )
        elif i <= 8:
            att = (
                f"reconciliation_{i}.xlsx",
                build_xlsx_bytes(
                    "Invoices",
                    ["InvoiceID", "Category", "AmountUSD", "Status"],
                    [[inv_no, "Accounts Payable", f"{amt:,.2f}", "Pending Approval"], [f"{inv_no}-B", "Tax", "420.00", "Cleared"]],
                ),
                "application",
                "vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        save(
            "Finance",
            f"Invoice {inv_no} - Payment Due ${amt:,.2f}",
            f"Accounts Payable <finance@velozity.com>",
            recipient,
            days_ago=rng.randint(2, 65),
            body=(
                f"Hello,\n\nPlease find invoice {inv_no} for ${amt:,.2f}. "
                f"This invoice covers approved Q4 budget remittance and billing reconciliation. "
                f"Kindly schedule wire transfer payment before the due date.\n\nRegards,\nFinance Department"
            ),
            attachment=att,
        )

    # 2. Operations (30 emails, 8 attachments — recent POs for "last month" query!)
    for i in range(1, 31):
        po_no = f"PO-2026-{700 + i}"
        if i <= 3:
            vendor_name, vendor_email = shared_vendors[i - 1]
            recipient = f"{vendor_name} <{vendor_email}>"
        else:
            recipient = f"Warehouse Ops <warehouse{i}@company.com>"
        days_ago = rng.randint(5, 28) if i <= 12 else rng.randint(10, 70)
        delayed_note = " Note: Carrier reported delayed delivery at regional freight hub." if i % 4 == 0 else ""
        att = None
        if i <= 4:
            att = (
                f"{po_no}.pdf",
                build_minimal_pdf([
                    f"PURCHASE ORDER {po_no}",
                    f"Warehouse Dispatch Schedule - Batch {i}",
                    f"Shipping Status: {'Delayed Delivery' if i % 4 == 0 else 'In Transit'}",
                    f"Total Order Value: ${rng.randint(2500, 15000):,.2f}",
                    "Includes freight tracking number and customs clearance reference.",
                ]),
                "application",
                "pdf",
            )
        elif i <= 8:
            att = (
                f"shipment_manifest_{po_no}.csv",
                build_csv_bytes(
                    ["PO_Number", "Item", "Qty", "Warehouse", "Delivery_Status"],
                    [[po_no, "Server Rack Unit", "12", "Chennai Hub", "Delayed" if i % 4 == 0 else "Dispatched"], [po_no, "Fiber Patch Kit", "40", "Bangalore Hub", "Received"]],
                ),
                "text",
                "csv",
            )
        save(
            "Operations",
            f"Purchase Order {po_no} Dispatch & Delivery Update",
            "Operations Team <ops@velozity.com>",
            recipient,
            days_ago=days_ago,
            body=(
                f"Hi Team,\n\nAttached are the logistics and inventory details for purchase order {po_no}. "
                f"Please verify shipment tracking number and confirm warehouse receiving schedule.{delayed_note}\n\nBest,\nOperations"
            ),
            attachment=att,
        )

    # 3. Vendors (28 emails, 5 attachments)
    for i in range(1, 29):
        is_delay_complaint = i <= 6
        subj = (
            f"Vendor Complaint: Delayed Delivery on Batch #{i}"
            if is_delay_complaint
            else f"Supplier SLA Review & Updated Quotation #{i}"
        )
        body = (
            f"Dear Velozity Team,\n\nAs your supplier partner, we are writing to lodge a formal vendor complaint "
            f"regarding the delayed delivery of shipment #{300 + i}. Lead time exceeded our SLA by 6 days. "
            f"Please advise on corrective action.\n\nVendor Relations"
            if is_delay_complaint
            else f"Hello,\n\nHere is our quarterly vendor portal update with supplier compliance status, "
            f"revised quotation catalog, and SLA metrics for upcoming RFQ cycles.\n\nThanks,\nSupplier Account Team"
        )
        att = None
        if i <= 3:
            att = (
                f"vendor_scorecard_{i}.csv",
                build_csv_bytes(
                    ["Vendor", "SLA_Compliance", "OnTime_Delivery_Pct", "Issue"],
                    [[f"Supplier {i}", "91%", "84%", "Delayed Delivery Complaint" if is_delay_complaint else "None"]],
                ),
                "text",
                "csv",
            )
        elif i <= 5:
            att = (
                f"supplier_quote_{i}.xlsx",
                build_xlsx_bytes(
                    "Quotes",
                    ["SKU", "UnitPrice", "LeadTimeDays"],
                    [[f"SKU-{100+i}", "48.50", "14"], [f"SKU-{200+i}", "92.00", "21"]],
                ),
                "application",
                "vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        save(
            "Vendors",
            subj,
            f"Supplier Contact <vendor{i}@suppliernet.com>",
            "Procurement <vendors@velozity.com>",
            days_ago=rng.randint(3, 60),
            body=body,
            attachment=att,
        )

    # 4. HR (28 emails, 4 attachments)
    for i in range(1, 29):
        topic = rng.choice(["Payroll Summary", "Candidate Interview", "Leave Request", "Employee Onboarding"])
        att = None
        if i <= 2:
            att = (
                f"payroll_register_{i}.xlsx",
                build_xlsx_bytes(
                    "Payroll",
                    ["EmployeeID", "Department", "SalaryUSD", "Status"],
                    [[f"EMP-{100+i}", "Engineering", "6500.00", "Approved"], [f"EMP-{200+i}", "Operations", "4800.00", "Approved"]],
                ),
                "application",
                "vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        elif i <= 4:
            att = (
                f"candidate_resume_{i}.pdf",
                build_minimal_pdf([
                    f"CANDIDATE RESUME #{i}",
                    "Role: Senior Python AI Engineer",
                    "Recruitment Pipeline Stage: Final Interview",
                    "Experience: 6 years in NLP, SQLite, FastAPI, Docker",
                ]),
                "application",
                "pdf",
            )
        save(
            "HR",
            f"HR Update: {topic} - Ref #{i}",
            "Human Resources <hr@velozity.com>",
            f"Employee {i} <staff{i}@velozity.com>",
            days_ago=rng.randint(1, 75),
            body=(
                f"Hi,\n\nThis message relates to {topic.lower()} for our employee records and recruitment workflow. "
                f"Please review benefits, PTO leave balance, salary timesheet details, and HR policy acknowledgment.\n\nHR Team"
            ),
            attachment=att,
        )

    # 5. Sales (28 emails, 4 attachments)
    for i in range(1, 29):
        deal_val = rng.choice([15000, 28000, 42000, 65000, 95000])
        att = None
        if i <= 4:
            att = (
                f"sales_proposal_{i}.pdf",
                build_minimal_pdf([
                    f"ENTERPRISE SALES PROPOSAL #{i}",
                    f"Estimated Contract Value: ${deal_val:,.2f}",
                    "Scope: Annual platform license, demo onboarding, and upsell options",
                    "Discovery call completed - awaiting renewal decision.",
                ]),
                "application",
                "pdf",
            )
        save(
            "Sales",
            f"Enterprise Proposal & Demo Follow-up (Deal #{i})",
            f"Account Executive <sales{i}@velozity.com>",
            f"Prospect Buyer <buyer{i}@enterprise.io>",
            days_ago=rng.randint(2, 65),
            body=(
                f"Hi,\n\nGreat speaking on our discovery call! Attached is our customized enterprise plan proposal "
                f"valued at ${deal_val:,.2f}. Let us know if you would like a pricing walkthrough to keep this deal moving in our pipeline.\n\nBest,\nSales"
            ),
            attachment=att,
        )

    # 6. Support (28 emails, 3 attachments)
    for i in range(1, 29):
        att = None
        if i <= 3:
            att = (
                f"support_ticket_log_{i}.csv",
                build_csv_bytes(
                    ["TicketID", "Severity", "Issue", "Status"],
                    [[f"TKT-{900+i}", "High", "Login failed and API outage error", "Escalated"]],
                ),
                "text",
                "csv",
            )
        save(
            "Support",
            f"Support Ticket #TKT-{900+i}: Customer Complaint & Technical Issue",
            f"Customer Support <customer{i}@clientorg.com>",
            "Helpdesk <support@velozity.com>",
            days_ago=rng.randint(1, 55),
            body=(
                f"Hello Support,\n\nWe received a customer complaint about slow performance, login failed errors, "
                f"and an unexpected crash during checkout. Ticket TKT-{900+i} needs technical support troubleshooting and escalation resolution.\n\nThanks"
            ),
            attachment=att,
        )

    # 7. Promotions (22 emails, 0 attachments)
    for i in range(1, 23):
        save(
            "Promotions",
            f"Special Limited Time Offer: Save 20% + Weekly Newsletter #{i}",
            f"Marketing Digest <promo{i}@clouddeals.io>",
            "Subscriber <info@velozity.com>",
            days_ago=rng.randint(1, 90),
            body=(
                f"Hi there!\n\nDon't miss our weekly newsletter digest! Enjoy a limited time discount promo and free trial "
                f"for our upcoming product update webinar event invite. Click unsubscribe anytime to opt out.\n\nMarketing Team"
            ),
        )

    # 8. Custom YAML Category: Legal (16 emails, 4 attachments)
    for i in range(1, 17):
        doc_type = "Mutual NDA" if i % 2 == 0 else "Master Services Agreement Contract"
        att = None
        if i <= 4:
            att = (
                f"legal_{'nda' if i % 2 == 0 else 'contract'}_{i}.pdf",
                build_minimal_pdf([
                    f"LEGAL DOCUMENT: {doc_type.upper()} #{i}",
                    "Status: PENDING SIGNATURE (DocuSign Envelope Ready)",
                    "Includes indemnification, liability cap, and GDPR compliance clauses.",
                    "Please review and return signed agreement to legal@velozity.com.",
                ]),
                "application",
                "pdf",
            )
        save(
            "Legal",
            f"{doc_type} #{i} - Action Required: Signature Needed",
            "Legal Counsel <legal@velozity.com>",
            f"Partner Counsel <counsel{i}@partnerfirm.com>",
            days_ago=rng.randint(1, 50),
            body=(
                f"Dear Counsel,\n\nPlease review the attached {doc_type} non-disclosure terms, liability clause, "
                f"and compliance notice. A signature via DocuSign is required by Friday to finalize the contract.\n\nRegards,\nLegal Department"
            ),
            attachment=att,
        )

    # 9. Ambiguous / Low-confidence emails (14 emails -> routed to "Needs review")
    ambiguous_templates = [
        ("Quick sync tomorrow?", "Are you free around 3pm for a brief chat about the upcoming milestone?"),
        ("Re: Notes from today", "Thanks for sharing those notes earlier. Let's circle back next week."),
        ("Office coffee machine", "Heads up, the machine on floor 2 is getting cleaned this afternoon."),
        ("FYI - Draft attached", "Sharing the latest draft here for visibility before our Thursday call."),
        ("Checking in", "Just wanted to check how things are progressing on your end."),
        ("Calendar invite update", "Moved our 10:00 AM room booking to Conference Room B."),
        ("Question about Tuesday", "Can someone confirm who is joining the Tuesday afternoon call?"),
    ]
    for i in range(1, 15):
        subj, body = ambiguous_templates[(i - 1) % len(ambiguous_templates)]
        save(
            "Needs review",
            f"{subj} (#{i})",
            f"Colleague {i} <person{i}@velozity.com>",
            "Team <team@velozity.com>",
            days_ago=rng.randint(1, 40),
            body=body,
        )

    return counts


def ingest_and_classify_all(config: Dict) -> Dict:
    storage = config["storage"]
    db = EmailDatabase(PROJECT_ROOT / storage["database_path"])
    classifier = EmailClassifier(config)
    emails_dir = PROJECT_ROOT / storage["emails_dir"]
    att_dir = PROJECT_ROOT / storage["attachments_dir"]

    parsed_items = ingest_directory(emails_dir, att_dir)
    for record, attachments in parsed_items:
        cls = classifier.classify(
            subject=record["subject"],
            sender=record["sender"],
            body=record["body"],
            attachments_text=record["attachments_text"],
            use_llm=False,  # Fast deterministic bootstrap; users can re-classify via LLM in UI.
        )
        record.update(cls)
        db.upsert_email(record, attachments)

    return db.get_stats()


def main() -> None:
    config = load_config()
    emails_dir = PROJECT_ROOT / config["storage"]["emails_dir"]
    att_dir = PROJECT_ROOT / config["storage"]["attachments_dir"]
    att_dir.mkdir(parents=True, exist_ok=True)
    for old_att in att_dir.glob("*"):
        if old_att.name != ".gitkeep" and old_att.is_file():
            old_att.unlink()

    print("Generating synthetic .eml dataset and attachments...")
    gen_counts = generate_emails(emails_dir)
    total_gen = sum(gen_counts.values())
    print(f"Generated {total_gen} emails across {len(gen_counts)} groups: {gen_counts}")

    print("Ingesting, parsing attachments, and classifying into SQLite + FTS5...")
    stats = ingest_and_classify_all(config)
    print(f"Done! DB Stats: {stats}")


if __name__ == "__main__":
    main()
