from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class EmailDatabase:
    """SQLite storage layer with FTS5 full-text search index across emails and attachments."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS emails (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT UNIQUE NOT NULL,
                    subject TEXT NOT NULL DEFAULT '',
                    sender TEXT NOT NULL DEFAULT '',
                    sender_email TEXT NOT NULL DEFAULT '',
                    sender_domain TEXT NOT NULL DEFAULT '',
                    recipient TEXT NOT NULL DEFAULT '',
                    recipient_email TEXT NOT NULL DEFAULT '',
                    recipient_domain TEXT NOT NULL DEFAULT '',
                    cc TEXT NOT NULL DEFAULT '',
                    date_iso TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL DEFAULT '',
                    attachments_text TEXT NOT NULL DEFAULT '',
                    attachment_count INTEGER NOT NULL DEFAULT 0,
                    amounts_json TEXT NOT NULL DEFAULT '[]',
                    max_amount REAL,
                    source_file TEXT NOT NULL DEFAULT '',
                    raw_folder_hint TEXT NOT NULL DEFAULT '',
                    folder TEXT NOT NULL DEFAULT 'Needs review',
                    predicted_category TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    classifier_source TEXT NOT NULL DEFAULT 'rule_based',
                    classification_reason TEXT NOT NULL DEFAULT '',
                    needs_review INTEGER NOT NULL DEFAULT 1,
                    ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS attachments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT '',
                    file_ext TEXT NOT NULL DEFAULT '',
                    file_path TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    extracted_text TEXT NOT NULL DEFAULT '',
                    parse_status TEXT NOT NULL DEFAULT 'ok',
                    parse_error TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (email_id) REFERENCES emails(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_emails_folder ON emails(folder);
                CREATE INDEX IF NOT EXISTS idx_emails_date ON emails(date_iso);
                CREATE INDEX IF NOT EXISTS idx_emails_max_amount ON emails(max_amount);
                CREATE INDEX IF NOT EXISTS idx_emails_recipient_email ON emails(recipient_email);
                CREATE INDEX IF NOT EXISTS idx_emails_sender_email ON emails(sender_email);
                CREATE INDEX IF NOT EXISTS idx_attachments_email_id ON attachments(email_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS emails_fts USING fts5(
                    email_id UNINDEXED,
                    subject,
                    sender,
                    recipient,
                    body,
                    attachments_text,
                    folder,
                    tokenize = 'porter unicode61'
                );
                """
            )

    def upsert_email(
        self,
        email_record: Dict[str, Any],
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Insert or update an email, its attachments, and synchronize its FTS5 row."""
        attachments = attachments or []
        amounts = email_record.get("amounts", [])
        amounts_json = json.dumps(amounts)
        max_amount = max(amounts) if amounts else None

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO emails (
                    message_id, subject, sender, sender_email, sender_domain,
                    recipient, recipient_email, recipient_domain, cc, date_iso,
                    body, attachments_text, attachment_count, amounts_json, max_amount,
                    source_file, raw_folder_hint, folder, predicted_category,
                    confidence, classifier_source, classification_reason, needs_review
                ) VALUES (
                    :message_id, :subject, :sender, :sender_email, :sender_domain,
                    :recipient, :recipient_email, :recipient_domain, :cc, :date_iso,
                    :body, :attachments_text, :attachment_count, :amounts_json, :max_amount,
                    :source_file, :raw_folder_hint, :folder, :predicted_category,
                    :confidence, :classifier_source, :classification_reason, :needs_review
                )
                ON CONFLICT(message_id) DO UPDATE SET
                    subject = excluded.subject,
                    sender = excluded.sender,
                    sender_email = excluded.sender_email,
                    sender_domain = excluded.sender_domain,
                    recipient = excluded.recipient,
                    recipient_email = excluded.recipient_email,
                    recipient_domain = excluded.recipient_domain,
                    cc = excluded.cc,
                    date_iso = excluded.date_iso,
                    body = excluded.body,
                    attachments_text = excluded.attachments_text,
                    attachment_count = excluded.attachment_count,
                    amounts_json = excluded.amounts_json,
                    max_amount = excluded.max_amount,
                    source_file = excluded.source_file,
                    raw_folder_hint = excluded.raw_folder_hint,
                    folder = excluded.folder,
                    predicted_category = excluded.predicted_category,
                    confidence = excluded.confidence,
                    classifier_source = excluded.classifier_source,
                    classification_reason = excluded.classification_reason,
                    needs_review = excluded.needs_review
                """,
                {
                    "message_id": email_record["message_id"],
                    "subject": email_record.get("subject", ""),
                    "sender": email_record.get("sender", ""),
                    "sender_email": email_record.get("sender_email", ""),
                    "sender_domain": email_record.get("sender_domain", ""),
                    "recipient": email_record.get("recipient", ""),
                    "recipient_email": email_record.get("recipient_email", ""),
                    "recipient_domain": email_record.get("recipient_domain", ""),
                    "cc": email_record.get("cc", ""),
                    "date_iso": email_record.get("date_iso", ""),
                    "body": email_record.get("body", ""),
                    "attachments_text": email_record.get("attachments_text", ""),
                    "attachment_count": len(attachments),
                    "amounts_json": amounts_json,
                    "max_amount": max_amount,
                    "source_file": email_record.get("source_file", ""),
                    "raw_folder_hint": email_record.get("raw_folder_hint", ""),
                    "folder": email_record.get("folder", "Needs review"),
                    "predicted_category": email_record.get("predicted_category", ""),
                    "confidence": float(email_record.get("confidence", 0.0)),
                    "classifier_source": email_record.get("classifier_source", "rule_based"),
                    "classification_reason": email_record.get("classification_reason", ""),
                    "needs_review": int(bool(email_record.get("needs_review", True))),
                },
            )

            row = conn.execute(
                "SELECT id FROM emails WHERE message_id = ?",
                (email_record["message_id"],),
            ).fetchone()
            email_id = int(row["id"])

            conn.execute("DELETE FROM attachments WHERE email_id = ?", (email_id,))
            for att in attachments:
                conn.execute(
                    """
                    INSERT INTO attachments (
                        email_id, filename, content_type, file_ext,
                        file_path, size_bytes, extracted_text, parse_status, parse_error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        email_id,
                        att.get("filename", ""),
                        att.get("content_type", ""),
                        att.get("file_ext", ""),
                        att.get("file_path", ""),
                        int(att.get("size_bytes", 0)),
                        att.get("extracted_text", ""),
                        att.get("parse_status", "ok"),
                        att.get("parse_error", ""),
                    ),
                )

            conn.execute("DELETE FROM emails_fts WHERE email_id = ?", (email_id,))
            conn.execute(
                """
                INSERT INTO emails_fts (
                    email_id, subject, sender, recipient, body, attachments_text, folder
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    email_id,
                    email_record.get("subject", ""),
                    email_record.get("sender", ""),
                    email_record.get("recipient", ""),
                    email_record.get("body", ""),
                    email_record.get("attachments_text", ""),
                    email_record.get("folder", "Needs review"),
                ),
            )

        return email_id

    def update_classification(
        self,
        email_id: int,
        folder: str,
        predicted_category: str,
        confidence: float,
        classifier_source: str,
        classification_reason: str,
        needs_review: bool,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE emails
                SET folder = ?, predicted_category = ?, confidence = ?,
                    classifier_source = ?, classification_reason = ?, needs_review = ?
                WHERE id = ?
                """,
                (
                    folder,
                    predicted_category,
                    float(confidence),
                    classifier_source,
                    classification_reason,
                    int(bool(needs_review)),
                    email_id,
                ),
            )
            conn.execute("UPDATE emails_fts SET folder = ? WHERE email_id = ?", (folder, email_id))

    def get_folder_counts(self) -> Dict[str, int]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT folder, COUNT(*) AS cnt FROM emails GROUP BY folder ORDER BY folder ASC"
            ).fetchall()
        return {str(r["folder"]): int(r["cnt"]) for r in rows}

    def get_stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            total_emails = conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]
            total_attachments = conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0]
            needs_review = conn.execute("SELECT COUNT(*) FROM emails WHERE needs_review = 1").fetchone()[0]
            avg_conf = conn.execute("SELECT COALESCE(AVG(confidence), 0.0) FROM emails").fetchone()[0]
        return {
            "total_emails": int(total_emails),
            "total_attachments": int(total_attachments),
            "needs_review": int(needs_review),
            "avg_confidence": float(avg_conf),
            "folder_counts": self.get_folder_counts(),
        }

    def list_emails(self, folder: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if folder and folder != "All":
                rows = conn.execute(
                    "SELECT * FROM emails WHERE folder = ? ORDER BY date_iso DESC, id DESC LIMIT ?",
                    (folder, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM emails ORDER BY date_iso DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_email(r) for r in rows]

    def get_email_by_id(self, email_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM emails WHERE id = ?", (email_id,)).fetchone()
            if not row:
                return None
            email = self._row_to_email(row)
            att_rows = conn.execute(
                "SELECT * FROM attachments WHERE email_id = ? ORDER BY id ASC",
                (email_id,),
            ).fetchall()
            email["attachments"] = [dict(ar) for ar in att_rows]
            return email

    def fetch_all_for_search(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM emails ORDER BY date_iso DESC").fetchall()
        return [self._row_to_email(r) for r in rows]

    def fts_search(self, match_query: str, limit: int = 50) -> Dict[int, float]:
        """Run an FTS5 MATCH query and return {email_id: positive_bm25_relevance}."""
        if not match_query.strip():
            return {}
        try:
            with self.connect() as conn:
                rows = conn.execute(
                    """
                    SELECT email_id, bm25(emails_fts, 3.0, 1.0, 1.0, 1.5, 2.0, 0.8) AS rank
                    FROM emails_fts
                    WHERE emails_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (match_query, limit),
                ).fetchall()
        except sqlite3.OperationalError:
            return {}

        if not rows:
            return {}

        # SQLite bm25() returns negative scores where more negative = better match
        raw = {int(r["email_id"]): max(0.0, -float(r["rank"])) for r in rows}
        max_score = max(raw.values()) if raw else 1.0
        if max_score <= 0:
            return {k: 0.5 for k in raw}
        return {k: v / max_score for k, v in raw.items()}

    def find_shared_vendor_emails(self, folders: Iterable[str]) -> set[int]:
        """Find emails where the same recipient_email received emails from multiple target folders."""
        folder_list = [f.lower() for f in folders]
        if len(folder_list) < 2:
            return set()
        placeholders = ",".join("?" for _ in folder_list)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT recipient_email
                FROM emails
                WHERE LOWER(folder) IN ({placeholders}) AND recipient_email != ''
                GROUP BY recipient_email
                HAVING COUNT(DISTINCT LOWER(folder)) >= ?
                """,
                (*folder_list, len(folder_list)),
            ).fetchall()
            shared_recipients = [r["recipient_email"] for r in rows]
            if not shared_recipients:
                return set()
            r_placeholders = ",".join("?" for _ in shared_recipients)
            id_rows = conn.execute(
                f"""
                SELECT id FROM emails
                WHERE recipient_email IN ({r_placeholders})
                  AND LOWER(folder) IN ({placeholders})
                """,
                (*shared_recipients, *folder_list),
            ).fetchall()
        return {int(r["id"]) for r in id_rows}

    @staticmethod
    def _row_to_email(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        try:
            item["amounts"] = json.loads(item.get("amounts_json") or "[]")
        except (ValueError, TypeError):
            item["amounts"] = []
        item["needs_review"] = bool(item.get("needs_review", 0))
        return item
