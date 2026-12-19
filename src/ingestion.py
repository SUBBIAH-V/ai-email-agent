from __future__ import annotations

import email
import hashlib
import mailbox
import re
from email import policy
from email.message import EmailMessage, Message
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from src.attachment_parser import parse_attachment_bytes

AMOUNT_REGEX = re.compile(
    r"(?:\$|USD\s*|EUR\s*|£|€)\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    r"|(?:total|amount|balance|invoice|value|budget|cost|sum|due|grand total)[:\s]+(?:\$|USD\s*)?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


def extract_amounts(text: str) -> List[float]:
    """Extract plausible monetary amounts from email body or attachment text."""
    amounts: List[float] = []
    seen = set()
    for match in AMOUNT_REGEX.finditer(text or ""):
        raw = match.group(1) or match.group(2)
        if not raw:
            continue
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        # Ignore small accidental numbers (e.g. years or page counts without currency)
        if val <= 0 or val > 100_000_000:
            continue
        if val not in seen:
            seen.add(val)
            amounts.append(val)
    return sorted(amounts)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned[:120] or "attachment.bin"


def _parse_address_parts(header_value: str) -> Tuple[str, str]:
    _, addr = parseaddr(header_value or "")
    addr = addr.strip().lower()
    domain = addr.split("@", 1)[1] if "@" in addr else ""
    return addr, domain


def _extract_date_iso(date_header: str) -> str:
    if not date_header:
        return ""
    try:
        dt = parsedate_to_datetime(date_header)
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        return ""


def _extract_body_and_attachments(
    msg: Message,
    attachments_dir: Path,
    email_hash: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    plain_parts: List[str] = []
    html_parts: List[str] = []
    attachments: List[Dict[str, Any]] = []

    attachments_dir.mkdir(parents=True, exist_ok=True)

    if msg.is_multipart():
        for part in msg.walk():
            content_disposition = str(part.get("Content-Disposition") or "").lower()
            filename = part.get_filename()
            content_type = part.get_content_type()

            if filename or "attachment" in content_disposition:
                payload = part.get_payload(decode=True) or b""
                safe_name = _safe_filename(filename or f"file_{len(attachments)+1}.bin")
                out_path = attachments_dir / f"{email_hash}_{safe_name}"
                out_path.write_bytes(payload)
                parsed = parse_attachment_bytes(safe_name, payload, content_type=content_type)
                parsed["file_path"] = str(out_path)
                attachments.append(parsed)
                continue

            if content_type == "text/plain":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    plain_parts.append(payload.decode(charset, errors="replace"))
            elif content_type == "text/html":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    html_parts.append(payload.decode(charset, errors="replace"))
    else:
        content_type = msg.get_content_type()
        payload = msg.get_payload(decode=True)
        if payload is not None:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if content_type == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)

    if plain_parts:
        body = "\n".join(p.strip() for p in plain_parts if p.strip())
    elif html_parts:
        soup = BeautifulSoup("\n".join(html_parts), "html.parser")
        body = soup.get_text(separator="\n", strip=True)
    else:
        body = ""

    return body.strip(), attachments


def parse_email_message(
    msg: Message,
    attachments_dir: Path,
    source_file: str = "",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Parse a Python email.message.Message into a normalized dict + parsed attachments."""
    subject = str(msg.get("Subject") or "(No Subject)").strip()
    sender = str(msg.get("From") or "").strip()
    recipient = str(msg.get("To") or "").strip()
    cc = str(msg.get("Cc") or "").strip()
    date_iso = _extract_date_iso(str(msg.get("Date") or ""))
    raw_msg_id = str(msg.get("Message-ID") or "").strip()
    raw_folder_hint = str(msg.get("X-Folder-Hint") or "").strip()

    if not raw_msg_id:
        digest = hashlib.sha1(f"{subject}|{sender}|{date_iso}|{source_file}".encode("utf-8")).hexdigest()
        raw_msg_id = f"<generated-{digest}@local>"

    email_hash = hashlib.sha1(raw_msg_id.encode("utf-8")).hexdigest()[:10]
    sender_email, sender_domain = _parse_address_parts(sender)
    recipient_email, recipient_domain = _parse_address_parts(recipient)

    body, attachments = _extract_body_and_attachments(msg, attachments_dir, email_hash)
    attachments_text = "\n\n".join(
        f"[Attachment: {att['filename']}]\n{att['extracted_text']}"
        for att in attachments
        if att.get("extracted_text")
    )

    combined_text = f"{subject}\n{body}\n{attachments_text}"
    amounts = extract_amounts(combined_text)

    record: Dict[str, Any] = {
        "message_id": raw_msg_id,
        "subject": subject,
        "sender": sender,
        "sender_email": sender_email,
        "sender_domain": sender_domain,
        "recipient": recipient,
        "recipient_email": recipient_email,
        "recipient_domain": recipient_domain,
        "cc": cc,
        "date_iso": date_iso,
        "body": body,
        "attachments_text": attachments_text,
        "amounts": amounts,
        "source_file": source_file,
        "raw_folder_hint": raw_folder_hint,
    }
    return record, attachments


def parse_eml_file(eml_path: str | Path, attachments_dir: str | Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    path = Path(eml_path)
    with path.open("rb") as fh:
        msg: EmailMessage = email.message_from_binary_file(fh, policy=policy.default)
    return parse_email_message(msg, Path(attachments_dir), source_file=str(path))


def ingest_directory(
    emails_dir: str | Path,
    attachments_dir: str | Path,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Ingest all .eml and .mbox files in a directory."""
    emails_path = Path(emails_dir)
    att_path = Path(attachments_dir)
    results: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []

    if not emails_path.exists():
        return results

    for eml_file in sorted(emails_path.glob("*.eml")):
        results.append(parse_eml_file(eml_file, att_path))

    for mbox_file in sorted(emails_path.glob("*.mbox")):
        mbox = mailbox.mbox(str(mbox_file))
        for idx, msg in enumerate(mbox):
            results.append(
                parse_email_message(msg, att_path, source_file=f"{mbox_file}#{idx}")
            )

    return results
