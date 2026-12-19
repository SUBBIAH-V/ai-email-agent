from __future__ import annotations

import email
import html
from email import policy
from typing import Dict

import pandas as pd
import streamlit as st

from src.classifier import EmailClassifier
from src.config_loader import get_category_names, get_project_root, load_config
from src.database import EmailDatabase
from src.ingestion import ingest_directory, parse_email_message
from src.llm_provider import LLMProvider
from src.search_agent import EmailSearchAgent

st.set_page_config(
    page_title="AI Email Agent — Velozity Global",
    page_icon="📬",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = get_project_root()

FOLDER_COLORS: Dict[str, str] = {
    "Finance": "#0f766e",
    "Operations": "#1d4ed8",
    "Vendors": "#6d28d9",
    "HR": "#be185d",
    "Sales": "#0369a1",
    "Support": "#b45309",
    "Promotions": "#475569",
    "Legal": "#991b1b",
    "Needs review": "#dc2626",
}

FOLDER_ICONS: Dict[str, str] = {
    "All": "📥",
    "Finance": "💰",
    "Operations": "🚚",
    "Vendors": "🤝",
    "HR": "👥",
    "Sales": "📈",
    "Support": "🛠️",
    "Promotions": "📣",
    "Legal": "⚖️",
    "Needs review": "⚠️",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            color: #f8fafc;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-sub {
            margin: 0.35rem 0 0 0;
            font-size: 0.96rem;
            color: #cbd5e1;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-hint {
            font-size: 0.76rem;
            color: #94a3b8;
            margin-top: 0.2rem;
        }
        .result-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
            transition: border-color 0.15s ease;
        }
        .result-card:hover {
            border-color: #94a3b8;
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            margin-bottom: 0.45rem;
        }
        .result-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            color: #ffffff;
            white-space: nowrap;
        }
        .score-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: #f1f5f9;
            color: #334155;
            margin-left: 0.35rem;
            white-space: nowrap;
        }
        .meta-line {
            font-size: 0.84rem;
            color: #475569;
            margin-bottom: 0.55rem;
        }
        .snippet-box {
            background: #f8fafc;
            border-left: 3px solid #0f766e;
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
            font-size: 0.89rem;
            color: #1e293b;
            margin-bottom: 0.5rem;
            line-height: 1.48;
        }
        .why-line {
            font-size: 0.80rem;
            color: #64748b;
        }
        .email-detail-header {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .email-body-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            white-space: pre-wrap;
            font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
            font-size: 0.92rem;
            line-height: 1.58;
            color: #1e293b;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def folder_color(name: str) -> str:
    return FOLDER_COLORS.get(name, "#334155")


def folder_icon(name: str) -> str:
    return FOLDER_ICONS.get(name, "🏷️")


def render_kpi(label: str, value: str, hint: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-hint">{html.escape(hint)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_services():
    config = load_config()
    db_path = ROOT / config["storage"]["database_path"]
    db = EmailDatabase(db_path)
    llm = LLMProvider(config)
    classifier = EmailClassifier(config, llm_provider=llm)
    search_agent = EmailSearchAgent(db, config)
    return config, db, llm, classifier, search_agent


def run_ingestion(config, db: EmailDatabase, classifier: EmailClassifier, use_llm: bool = False) -> int:
    emails_dir = ROOT / config["storage"]["emails_dir"]
    att_dir = ROOT / config["storage"]["attachments_dir"]
    parsed_items = ingest_directory(emails_dir, att_dir)
    for record, attachments in parsed_items:
        cls = classifier.classify(
            subject=record["subject"],
            sender=record["sender"],
            body=record["body"],
            attachments_text=record["attachments_text"],
            use_llm=use_llm,
        )
        record.update(cls)
        db.upsert_email(record, attachments)
    return len(parsed_items)


def main() -> None:
    inject_custom_css()
    config, db, llm, classifier, search_agent = init_services()
    stats = db.get_stats()
    folder_counts = stats["folder_counts"]
    configured_categories = get_category_names(config, include_needs_review=True)
    threshold = float(config["classification"]["confidence_threshold"])

    # Hero Banner
    st.markdown(
        """
        <div class="hero-card">
            <p class="hero-title">📬 AI Email Agent</p>
            <p class="hero-sub">
                Intelligent email ingestion &bull; PDF / CSV / XLSX attachment parsing &bull;
                Dynamic YAML sorting &bull; Hybrid FTS5 + semantic search
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Indexed Emails", f"{stats['total_emails']:,}", "SQLite + FTS5 ready")
    with k2:
        render_kpi("Attachments", f"{stats['total_attachments']:,}", "PDF, CSV & XLSX parsed")
    with k3:
        render_kpi("Needs Review", f"{stats['needs_review']:,}", f"Confidence < {threshold:.2f}")
    with k4:
        render_kpi("Avg Confidence", f"{stats['avg_confidence']:.2f}", "Calibrated scoring")
    with k5:
        provider_label = llm.active_provider.replace("_", " ").title()
        render_kpi("Classifier Mode", provider_label, "Configured via YAML/.env")

    st.write("")

    # Sidebar Navigation & Controls
    with st.sidebar:
        st.markdown("### 📂 Folders")
        folder_options = ["All"] + configured_categories
        for extra in sorted(folder_counts.keys()):
            if extra not in folder_options:
                folder_options.append(extra)

        def fmt_folder(name: str) -> str:
            icon = folder_icon(name)
            count = stats["total_emails"] if name == "All" else folder_counts.get(name, 0)
            return f"{icon} {name} ({count})"

        selected_folder = st.radio(
            "Browse folder",
            options=folder_options,
            format_func=fmt_folder,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### ⚡ Pipeline Actions")
        use_llm_reclassify = st.toggle(
            "Use LLM API if configured",
            value=llm.is_llm_available(),
            disabled=not llm.is_llm_available(),
        )

        if st.button("🔄 Re-ingest & Re-classify", use_container_width=True, type="primary"):
            with st.spinner("Ingesting emails and parsing attachments..."):
                count = run_ingestion(config, db, classifier, use_llm=use_llm_reclassify)
            st.toast(f"Processed {count} emails successfully.", icon="✅")
            st.rerun()

        if st.button("🏷️ Apply YAML Categories Only", use_container_width=True):
            with st.spinner("Re-classifying emails from config.yaml..."):
                for item in db.fetch_all_for_search():
                    cls = classifier.classify(
                        subject=item["subject"],
                        sender=item["sender"],
                        body=item["body"],
                        attachments_text=item["attachments_text"],
                        use_llm=use_llm_reclassify,
                    )
                    db.update_classification(
                        email_id=item["id"],
                        folder=cls["folder"],
                        predicted_category=cls["predicted_category"],
                        confidence=cls["confidence"],
                        classifier_source=cls["classifier_source"],
                        classification_reason=cls["classification_reason"],
                        needs_review=cls["needs_review"],
                    )
            st.toast("Applied latest config.yaml categories.", icon="✅")
            st.rerun()

        st.divider()
        st.markdown("### 📤 Upload Email")
        uploaded = st.file_uploader(
            "Drop a .eml file to ingest live",
            type=["eml"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            raw_bytes = uploaded.read()
            msg = email.message_from_bytes(raw_bytes, policy=policy.default)
            att_dir = ROOT / config["storage"]["attachments_dir"]
            record, attachments = parse_email_message(msg, att_dir, source_file=uploaded.name)
            cls = classifier.classify(
                subject=record["subject"],
                sender=record["sender"],
                body=record["body"],
                attachments_text=record["attachments_text"],
                use_llm=use_llm_reclassify,
            )
            record.update(cls)
            db.upsert_email(record, attachments)
            st.success(f"Ingested → **{cls['folder']}** ({cls['confidence']:.2f})")

        st.divider()
        st.caption(
            f"Threshold: **{threshold:.2f}**  \n"
            f"Active categories: **{len(config['classification']['categories'])}** (YAML)"
        )

    # Main Workspace Tabs
    tab_search, tab_inbox, tab_overview, tab_config = st.tabs(
        [
            "🔎 Natural Language Search",
            "📂 Folders & Email Reader",
            "📊 Inbox Overview",
            "⚙️ YAML Configuration",
        ]
    )

    # --- TAB 1: NATURAL LANGUAGE SEARCH ---
    with tab_search:
        st.markdown("#### Ask your inbox in plain English")
        st.caption(
            "Hybrid retrieval combines **SQLite FTS5 BM25**, **TF-IDF semantic similarity**, and "
            "**structured filters** (amounts, dates, attachments, and shared vendors)."
        )

        sample_queries = [
            "Invoices above 5,000",
            "Vendor complains about delayed delivery",
            "Purchase orders mentioned in attachments last month",
            "Finance and operations sent to same vendor",
            "Contracts or NDAs needing signature",
        ]

        q_cols = st.columns(len(sample_queries))
        for i, sq in enumerate(sample_queries):
            if q_cols[i].button(sq, key=f"sq_{i}", use_container_width=True):
                st.session_state["nl_query"] = sq

        query_col, btn_col = st.columns([5, 1])
        query = query_col.text_input(
            "Search query",
            value=st.session_state.get("nl_query", ""),
            placeholder="e.g., Invoices above 5,000 or Contracts or NDAs needing signature",
            label_visibility="collapsed",
        )
        if btn_col.button("Clear", use_container_width=True):
            st.session_state["nl_query"] = ""
            st.rerun()

        if query.strip():
            output = search_agent.search(query, top_k=5)
            results = output["results"]
            parsed = output.get("parsed") or {}

            # Display detected filter pills
            pills = []
            if parsed.get("min_amount") is not None:
                pills.append(f"Amount > ${parsed['min_amount']:,.0f}")
            if parsed.get("max_amount") is not None:
                pills.append(f"Amount < ${parsed['max_amount']:,.0f}")
            if parsed.get("date_after"):
                pills.append(f"After {parsed['date_after']}")
            if parsed.get("require_attachment"):
                pills.append("Has Attachment")
            if parsed.get("shared_vendor_folders"):
                pills.append("Shared Vendor: " + " & ".join(parsed["shared_vendor_folders"]))
            elif parsed.get("folder_hints"):
                pills.append("Folder Boost: " + ", ".join(parsed["folder_hints"]))

            if pills:
                pill_html = " ".join(
                    f'<span class="score-pill">🔎 {html.escape(p)}</span>' for p in pills
                )
                st.markdown(f"**Detected filters:** {pill_html}", unsafe_allow_html=True)

            with st.expander("View full query interpretation (JSON)"):
                st.json(parsed)

            if not results:
                st.info("No matching emails found. Try broadening your query or removing filters.")
            else:
                st.markdown(f"**Top {len(results)} matching results**")
                for rank, res in enumerate(results, start=1):
                    color = folder_color(res["folder"])
                    amt_pill = (
                        f'<span class="score-pill">💵 ${res["max_amount"]:,.2f}</span>'
                        if res.get("max_amount")
                        else ""
                    )
                    att_pill = (
                        f'<span class="score-pill">📎 {res["attachment_count"]}</span>'
                        if res.get("attachment_count", 0) > 0
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-header">
                                <p class="result-title">{rank}. {html.escape(res['subject'])}</p>
                                <div>
                                    <span class="badge" style="background:{color};">
                                        {html.escape(folder_icon(res['folder']))} {html.escape(res['folder'])}
                                    </span>
                                    <span class="score-pill">Score {res['score']:.3f}</span>
                                    {amt_pill}{att_pill}
                                </div>
                            </div>
                            <div class="meta-line">
                                <strong>From:</strong> {html.escape(res['sender'])} &nbsp;&bull;&nbsp;
                                <strong>To:</strong> {html.escape(res['recipient'])} &nbsp;&bull;&nbsp;
                                <strong>Date:</strong> {html.escape((res['date_iso'] or '')[:10])}
                            </div>
                            <div class="snippet-box">{html.escape(res['snippet'])}</div>
                            <div class="why-line">
                                <strong>Why it matched:</strong> {html.escape(res['why_matched'])}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.info(
                "Click one of the **quick sample queries** above or type your own question "
                "to search across email bodies and extracted attachment text."
            )

    # --- TAB 2: FOLDERS & EMAIL READER ---
    with tab_inbox:
        st.markdown(f"#### {folder_icon(selected_folder)} {selected_folder}")
        emails = db.list_emails(folder=selected_folder, limit=500)

        if not emails:
            st.warning(
                "No emails in this folder yet. Click **Re-ingest & Re-classify** or run "
                "`python scripts/generate_dataset.py`."
            )
        else:
            f1, f2 = st.columns([3, 1])
            text_filter = f1.text_input(
                "Filter current folder",
                placeholder="Filter by subject, sender, or recipient...",
                label_visibility="collapsed",
            )
            only_with_att = f2.checkbox("With attachments only", value=False)

            filtered = emails
            if text_filter.strip():
                needle = text_filter.strip().lower()
                filtered = [
                    e
                    for e in filtered
                    if needle in (e["subject"] or "").lower()
                    or needle in (e["sender"] or "").lower()
                    or needle in (e["recipient"] or "").lower()
                ]
            if only_with_att:
                filtered = [e for e in filtered if int(e.get("attachment_count", 0)) > 0]

            if not filtered:
                st.info("No emails match the current filter.")
            else:
                table_rows = [
                    {
                        "ID": e["id"],
                        "Date": (e["date_iso"] or "")[:10],
                        "Folder": e["folder"],
                        "Confidence": float(e["confidence"]),
                        "Attachments": int(e["attachment_count"]),
                        "Max Amount": f"${e['max_amount']:,.2f}" if e.get("max_amount") else "—",
                        "Subject": e["subject"],
                        "Sender": e["sender"],
                    }
                    for e in filtered
                ]
                st.dataframe(
                    pd.DataFrame(table_rows),
                    use_container_width=True,
                    hide_index=True,
                    height=260,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                    },
                )

                selected_id = st.selectbox(
                    "Open email",
                    options=[e["id"] for e in filtered],
                    format_func=lambda eid: next(
                        f"[{e['id']}] {e['subject']} — {e['folder']} ({e['confidence']:.2f})"
                        for e in filtered
                        if e["id"] == eid
                    ),
                )
                detail = db.get_email_by_id(selected_id)
                if detail:
                    badge_color = folder_color(detail["folder"])
                    st.markdown(
                        f"""
                        <div class="email-detail-header">
                            <div class="result-header">
                                <p class="result-title" style="font-size:1.2rem;">
                                    {html.escape(detail['subject'])}
                                </p>
                                <div>
                                    <span class="badge" style="background:{badge_color};">
                                        {html.escape(folder_icon(detail['folder']))} {html.escape(detail['folder'])}
                                    </span>
                                    <span class="score-pill">Confidence {detail['confidence']:.2f}</span>
                                </div>
                            </div>
                            <div class="meta-line" style="margin-bottom:0.25rem;">
                                <strong>From:</strong> {html.escape(detail['sender'])} &nbsp;&bull;&nbsp;
                                <strong>To:</strong> {html.escape(detail['recipient'])} &nbsp;&bull;&nbsp;
                                <strong>Date:</strong> {html.escape(detail['date_iso'])}
                            </div>
                            <div class="why-line">
                                <strong>Classifier:</strong> {html.escape(detail['classifier_source'])}
                                &nbsp;&bull;&nbsp; <strong>Predicted:</strong> {html.escape(detail['predicted_category'])}
                                &nbsp;&bull;&nbsp; {html.escape(detail['classification_reason'])}
                            </div>
                        </div>
                        <div class="email-body-box">{html.escape(detail['body'])}</div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if detail.get("attachments"):
                        st.markdown(f"##### 📎 Extracted Attachments ({len(detail['attachments'])})")
                        for att in detail["attachments"]:
                            with st.expander(
                                f"{att['filename']}  ({att['file_ext']}, {att['size_bytes']:,} bytes · {att['parse_status']})"
                            ):
                                if att.get("parse_error"):
                                    st.error(att["parse_error"])
                                st.code(
                                    att.get("extracted_text") or "(No text extracted)",
                                    language="text",
                                )

    # --- TAB 3: OVERVIEW / ANALYTICS ---
    with tab_overview:
        st.markdown("#### Inbox Classification Breakdown")
        if not folder_counts:
            st.info("No data indexed yet.")
        else:
            c_left, c_right = st.columns([3, 2])
            dist_df = pd.DataFrame(
                [
                    {"Folder": k, "Emails": v}
                    for k, v in sorted(folder_counts.items(), key=lambda x: x[1], reverse=True)
                ]
            ).set_index("Folder")
            with c_left:
                st.bar_chart(dist_df, height=340, color="#0f766e")
            with c_right:
                pct_rows = [
                    {
                        "Folder": f"{folder_icon(k)} {k}",
                        "Emails": v,
                        "Share": f"{(v / max(stats['total_emails'], 1)) * 100:.1f}%",
                    }
                    for k, v in sorted(folder_counts.items(), key=lambda x: x[1], reverse=True)
                ]
                st.dataframe(pd.DataFrame(pct_rows), use_container_width=True, hide_index=True, height=340)

    # --- TAB 4: YAML CONFIGURATION ---
    with tab_config:
        st.markdown("#### Dynamic Categories (`config.yaml`)")
        st.info(
            "Adding, editing, or removing a category in `config.yaml` requires **zero Python code changes**. "
            "After editing `config.yaml`, click **Apply YAML Categories Only** in the sidebar."
        )
        cat_df = pd.DataFrame(
            [
                {
                    "Category": f"{folder_icon(c['name'])} {c['name']}",
                    "Description": c.get("description", ""),
                    "Keywords": ", ".join(c.get("keywords", [])) or "(auto-derived from description)",
                }
                for c in config["classification"]["categories"]
            ]
        )
        st.dataframe(cat_df, use_container_width=True, hide_index=True)

        with st.expander("View full runtime configuration (JSON)"):
            st.json(config)


if __name__ == "__main__":
    main()
