from __future__ import annotations

import email
from email import policy
from pathlib import Path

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
)

ROOT = get_project_root()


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


def main():
    config, db, llm, classifier, search_agent = init_services()
    stats = db.get_stats()
    folder_counts = stats["folder_counts"]
    configured_categories = get_category_names(config, include_needs_review=True)

    st.title("📬 AI Email Agent")
    st.caption(
        "Email ingestion · Attachment extraction (PDF/CSV/XLSX) · "
        "Dynamic YAML classification · Hybrid FTS5 + semantic search"
    )

    # Top metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Emails Indexed", stats["total_emails"])
    m2.metric("Attachments Parsed", stats["total_attachments"])
    m3.metric("Needs Review", stats["needs_review"])
    m4.metric("Avg Confidence", f"{stats['avg_confidence']:.2f}")
    m5.metric("Active Provider", llm.active_provider.upper())

    # Sidebar controls
    with st.sidebar:
        st.header("Folders")
        folder_options = ["All"] + configured_categories
        for extra in sorted(folder_counts.keys()):
            if extra not in folder_options:
                folder_options.append(extra)

        def fmt_folder(name: str) -> str:
            if name == "All":
                return f"All ({stats['total_emails']})"
            return f"{name} ({folder_counts.get(name, 0)})"

        selected_folder = st.radio(
            "Browse folder",
            options=folder_options,
            format_func=fmt_folder,
            label_visibility="collapsed",
        )

        st.divider()
        st.header("Actions")
        use_llm_reclassify = st.checkbox(
            "Use configured LLM if API key is set",
            value=llm.is_llm_available(),
            disabled=not llm.is_llm_available(),
        )
        if st.button("Re-ingest & Re-classify", use_container_width=True):
            with st.spinner("Processing emails and attachments..."):
                count = run_ingestion(config, db, classifier, use_llm=use_llm_reclassify)
            st.success(f"Processed {count} emails.")
            st.rerun()

        if st.button("Re-classify DB Only (Apply YAML Changes)", use_container_width=True):
            with st.spinner("Applying config.yaml categories..."):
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
            st.success("Re-classification complete.")
            st.rerun()

        uploaded = st.file_uploader("Upload .eml email", type=["eml"])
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
            st.success(f"Ingested '{record['subject']}' -> {cls['folder']} ({cls['confidence']:.2f})")

        st.divider()
        st.caption(
            f"Threshold: **{config['classification']['confidence_threshold']}**  \n"
            f"Categories: **{len(config['classification']['categories'])}** (YAML)"
        )

    tab_search, tab_inbox, tab_config = st.tabs(
        ["🔎 Natural Language Search", "📂 Folders & Email Reader", "⚙️ YAML Configuration"]
    )

    with tab_search:
        st.subheader("Ask your inbox in plain English")
        sample_queries = [
            "Invoices above 5,000",
            "Vendor complains about delayed delivery",
            "Purchase orders mentioned in attachments last month",
            "Finance and operations sent to same vendor",
            "Contracts or NDAs needing signature",
        ]
        st.write("Quick sample queries:")
        cols = st.columns(len(sample_queries))
        for i, sq in enumerate(sample_queries):
            if cols[i].button(sq, key=f"sq_{i}", use_container_width=True):
                st.session_state["nl_query"] = sq

        query = st.text_input(
            "Search query",
            value=st.session_state.get("nl_query", ""),
            placeholder="e.g., Invoices above 5,000 or Contracts or NDAs needing signature",
        )

        if query.strip():
            output = search_agent.search(query, top_k=5)
            results = output["results"]
            parsed = output.get("parsed") or {}
            with st.expander("Query interpretation (structured filters + keywords)"):
                st.json(parsed)

            if not results:
                st.info("No matching emails found. Try broadening your query.")
            else:
                st.success(f"Showing top {len(results)} results")
                for rank, res in enumerate(results, start=1):
                    with st.container(border=True):
                        c1, c2 = st.columns([4, 1])
                        c1.markdown(f"### {rank}. {res['subject']}")
                        c2.markdown(
                            f"**Folder:** `{res['folder']}`  \n"
                            f"**Score:** `{res['score']:.3f}`"
                        )
                        st.markdown(
                            f"**From:** {res['sender']} &nbsp;|&nbsp; "
                            f"**To:** {res['recipient']} &nbsp;|&nbsp; "
                            f"**Date:** {res['date_iso'][:10]}"
                        )
                        st.markdown(f"**Snippet:** {res['snippet']}")
                        st.caption(f"**Why it matched:** {res['why_matched']}")

    with tab_inbox:
        st.subheader(f"Folder: {selected_folder}")
        emails = db.list_emails(folder=selected_folder, limit=500)
        if not emails:
            st.warning(
                "No emails in this folder. Run `python scripts/generate_dataset.py` to load the synthetic dataset."
            )
        else:
            table_rows = [
                {
                    "ID": e["id"],
                    "Date": (e["date_iso"] or "")[:10],
                    "Folder": e["folder"],
                    "Confidence": f"{e['confidence']:.2f}",
                    "Attachments": e["attachment_count"],
                    "Max Amount": f"${e['max_amount']:,.2f}" if e.get("max_amount") else "-",
                    "Subject": e["subject"],
                    "From": e["sender"],
                }
                for e in emails
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True, height=280)

            selected_id = st.selectbox(
                "Inspect email",
                options=[e["id"] for e in emails],
                format_func=lambda eid: next(
                    f"[{e['id']}] {e['subject']} ({e['folder']}, {e['confidence']:.2f})"
                    for e in emails
                    if e["id"] == eid
                ),
            )
            detail = db.get_email_by_id(selected_id)
            if detail:
                with st.container(border=True):
                    st.markdown(f"#### {detail['subject']}")
                    d1, d2 = st.columns(2)
                    d1.markdown(
                        f"**From:** {detail['sender']}  \n"
                        f"**To:** {detail['recipient']}  \n"
                        f"**Date:** {detail['date_iso']}"
                    )
                    d2.markdown(
                        f"**Folder:** `{detail['folder']}`  \n"
                        f"**Predicted:** `{detail['predicted_category']}` "
                        f"(confidence `{detail['confidence']:.2f}`, source `{detail['classifier_source']}`)  \n"
                        f"**Reason:** {detail['classification_reason']}"
                    )
                    st.divider()
                    st.text(detail["body"])

                    if detail.get("attachments"):
                        st.divider()
                        st.markdown(f"**Attachments ({len(detail['attachments'])})**")
                        for att in detail["attachments"]:
                            with st.expander(
                                f"📎 {att['filename']} ({att['file_ext']}, {att['size_bytes']} bytes, status: {att['parse_status']})"
                            ):
                                if att.get("parse_error"):
                                    st.error(att["parse_error"])
                                st.text(att.get("extracted_text") or "(No text extracted)")

    with tab_config:
        st.subheader("Dynamic Categories (`config.yaml`)")
        st.write(
            "Adding, editing, or removing a category in `config.yaml` requires **no Python code changes**. "
            "After editing `config.yaml`, click **Re-classify DB Only (Apply YAML Changes)** in the sidebar."
        )
        cat_df = pd.DataFrame(
            [
                {
                    "Category": c["name"],
                    "Description": c.get("description", ""),
                    "Keywords": ", ".join(c.get("keywords", [])),
                }
                for c in config["classification"]["categories"]
            ]
        )
        st.dataframe(cat_df, use_container_width=True, hide_index=True)
        with st.expander("Raw configuration dictionary"):
            st.json(config)


if __name__ == "__main__":
    main()
