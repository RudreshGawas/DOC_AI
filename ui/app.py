"""DocuBench AI — Streamlit Review & Evaluation Dashboard."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("BACKEND_API_KEY", "docubench-dev-key")
MAX_UPLOAD_SIZE_MB = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "25"))

st.set_page_config(
    page_title="DocuBench · Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --text-color: #17243a;
        --background-color: #f5f7fb;
        --secondary-background-color: #ffffff;
        --primary-color: #147d78;
    }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stAppViewContainer"] {
        background: #f5f7fb; color: #17243a;
        --text-color: #17243a; --background-color: #f5f7fb;
        --secondary-background-color: #ffffff;
    }
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] {
        color: #17243a !important;
    }
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea {
        color: #17243a !important; background: #ffffff !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stAppViewContainer"] [data-baseweb="select"] > div {
        color: #17243a !important; background: #ffffff !important;
    }
    [data-testid="stSidebar"] { background: #101d32; }
    [data-testid="stSidebar"] * { color: #e8eef8; }
    [data-testid="stSidebar"] input {
        color: #17243a !important; background: #ffffff !important;
    }
    .hero {
        padding: 1.5rem 1.8rem; border-radius: 20px; color: white;
        background: linear-gradient(115deg, #10243d 0%, #174e67 55%, #227e86 100%);
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2.15rem; color: white !important; }
    .hero p { margin: .45rem 0 0; color: #d7e8ef; font-size: 1rem; }
    .eyebrow {
        color: #9de4d1; text-transform: uppercase; letter-spacing: .12em;
        font-size: .72rem; font-weight: 700; margin-bottom: .45rem;
    }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #e6ebf2; border-radius: 14px;
        padding: .8rem 1rem;
    }
    [data-testid="stTabs"] button { color: #52657d; font-weight: 650; }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #91a6b8; border-radius: 14px; background: white;
    }
    .answer-copy { font-size: 1.12rem; line-height: 1.65; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_headers() -> dict[str, str]:
    return {"X-API-Key": st.session_state.get("api_key", API_KEY)}


def api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{st.session_state.get('backend_url', BACKEND_URL)}{path}"
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(url, headers=api_headers(), params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, json_body: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{st.session_state.get('backend_url', BACKEND_URL)}{path}"
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(url, headers=api_headers(), json=json_body, params=params)
        resp.raise_for_status()
        return resp.json()


def api_upload(uploaded_file: Any, patient_id: str | None) -> dict[str, Any]:
    url = f"{st.session_state.get('backend_url', BACKEND_URL)}/documents/upload"
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
    data = {"patient_id": patient_id} if patient_id else {}
    with httpx.Client(timeout=180.0) as client:
        response = client.post(url, headers=api_headers(), files=files, data=data)
        response.raise_for_status()
        return response.json()


def api_error_detail(error: httpx.HTTPError) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json()
        except ValueError:
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, str):
            return detail
        return f"Request failed with status {error.response.status_code}."
    return str(error)


def main() -> None:
    with st.sidebar:
        st.markdown("## DocuBench")
        st.caption("DOCUMENT INTELLIGENCE")
        st.divider()
        st.subheader("Connection")
        st.text_input("Backend URL", value=BACKEND_URL, key="backend_url")
        st.text_input("API Key", value=API_KEY, type="password", key="api_key")

        try:
            health = api_get("/health")
            docs_payload = api_get("/documents")
            docs = docs_payload.get("documents", [])
            st.success("Backend connected")
            st.caption(
                f"{len(docs)} documents · {health['indexed_chunks']} indexed passages"
            )
        except httpx.HTTPError as exc:
            st.error(f"Backend unavailable: {api_error_detail(exc)}")
            st.info("Start FastAPI with: `uvicorn src.api.main:app --reload`")
            return

        st.divider()
        with st.expander("Developer tools"):
            if st.button("Load synthetic sample documents", use_container_width=True):
                try:
                    with st.spinner("Preparing and indexing sample documents..."):
                        result = api_post("/documents/bootstrap")
                    st.success(
                        f"Ready: {result['documents_ingested']} documents, "
                        f"{result['chunks_indexed']} passages."
                    )
                    st.rerun()
                except httpx.HTTPError as exc:
                    st.error(api_error_detail(exc))

            st.caption(
                f"Embeddings: {'offline fallback' if health['embedding_fallback'] else 'local model'}"
            )
            st.caption(
                f"Answer model: {'live provider' if health['live_llm_available'] else 'offline fallback'}"
            )

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">DocuBench AI · Secure document workspace</div>
            <h1>Find the information inside your documents.</h1>
            <p>Upload PDFs, ask a question in plain language, and verify every answer against its source.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metric_docs, metric_chunks, metric_llm = st.columns(3)
    metric_docs.metric("Documents", len(docs), help="Documents available to your API key")
    metric_chunks.metric("Indexed passages", health["indexed_chunks"])
    metric_llm.metric(
        "Answer service",
        "Live" if health["live_llm_available"] else "Offline-ready",
        help="Offline mode still returns grounded answers from indexed documents.",
    )

    upload_notice = st.session_state.pop("upload_notice", None)
    if upload_notice:
        st.success(
            f"Added **{upload_notice['filename']}** · "
            f"`{upload_notice['document_id']}` is ready to search."
        )

    tabs = st.tabs(
        [
            "Workspace",
            "Documents",
            "Extraction & conflicts",
            "Evaluation",
            "Retrieval comparison",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Upload and retrieval workspace
    # ------------------------------------------------------------------
    with tabs[0]:
        upload_col, query_col = st.columns([0.9, 1.1], gap="large")
        with upload_col:
            st.subheader("Add a document")
            st.caption("PDF files are parsed, indexed, and immediately searchable.")
            upload_key = f"workspace_pdf_{st.session_state.get('upload_counter', 0)}"
            uploaded = st.file_uploader(
                "Choose a PDF",
                type=["pdf"],
                help=(
                    "Upload a text-based or scanned PDF. "
                    f"Maximum file size: {MAX_UPLOAD_SIZE_MB} MB."
                ),
                key=upload_key,
            )
            patient_id = st.text_input(
                "Patient ID (optional)",
                placeholder="e.g. PAT-001",
                help="Add an ID to make patient-scoped search easier.",
            )
            if uploaded:
                st.caption(f"**{uploaded.name}** · {uploaded.size / (1024 * 1024):.2f} MB")
                if uploaded.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                    st.error(f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit.")
            if st.button(
                "Upload and index",
                type="primary",
                use_container_width=True,
                disabled=uploaded is None
                or uploaded.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024,
            ):
                try:
                    with st.spinner("Reading and indexing your PDF..."):
                        result = api_upload(uploaded, patient_id.strip() or None)
                    document = result["document"]
                    st.session_state["upload_notice"] = {
                        "filename": uploaded.name,
                        "document_id": document["document_id"],
                    }
                    st.session_state["upload_counter"] = (
                        st.session_state.get("upload_counter", 0) + 1
                    )
                    st.rerun()
                except httpx.HTTPError as exc:
                    st.error(f"Upload failed: {api_error_detail(exc)}")

            st.info(
                "Answers are grounded in indexed passages. Check the source pages before relying on extracted information.",
                icon="🔎",
            )

        with query_col:
            st.subheader("Ask your documents")
            st.caption("Search across indexed PDFs and get answers with page-level citations.")
            question = st.text_area(
                "What would you like to find?",
                placeholder="Example: What is the insurance ID for Aarav Shah?",
                height=100,
                max_chars=2000,
                key="workspace_question",
            )
            filter_col, type_col, k_col = st.columns([1.2, 1.2, 0.8])
            patient_options = sorted(
                {doc["patient_id"] for doc in docs if doc.get("patient_id")}
            )
            with filter_col:
                selected_patient = st.selectbox(
                    "Patient",
                    ["All patients", *patient_options],
                    key="workspace_patient_filter",
                )
            with type_col:
                selected_type = st.selectbox(
                    "Document type",
                    ["All types", "referral", "insurance", "authorization"],
                    key="workspace_type_filter",
                )
            with k_col:
                top_k = st.selectbox("Sources", [3, 5, 8], index=1, key="workspace_top_k")

            if not docs:
                st.info("Upload a PDF or load sample documents before searching.")
            if st.button(
                "Search documents",
                type="primary",
                use_container_width=True,
                disabled=len(question.strip()) < 2 or not docs,
            ):
                payload: dict[str, Any] = {
                    "question": question.strip(),
                    "retrieval_mode": "hybrid_rerank",
                    "top_k": top_k,
                }
                if selected_patient != "All patients":
                    payload["patient_id"] = selected_patient
                if selected_type != "All types":
                    payload["document_type"] = selected_type
                try:
                    with st.spinner("Searching and checking the source passages..."):
                        st.session_state["last_query"] = api_post("/query", json_body=payload)
                except httpx.HTTPError as exc:
                    st.error(f"Search failed: {api_error_detail(exc)}")

            answer = st.session_state.get("last_query")
            if answer:
                st.divider()
                st.caption(f"Question · {answer['question']}")
                if answer["abstained"]:
                    st.warning(answer["answer"], icon="⚠️")
                else:
                    st.markdown(answer["answer"])
                st.caption(
                    f"{answer['retrieval_mode']} · {answer['model_used']} · "
                    f"{answer['latency_ms']:.0f} ms · "
                    f"${answer['estimated_cost_usd']:.5f}"
                )

                citations = answer.get("citations", [])
                if citations:
                    st.markdown("**Sources**")
                    for citation in citations:
                        with st.container(border=True):
                            st.markdown(
                                f"**{citation['filename']}** · "
                                f"{citation['document_id']} · Page {citation['page_number']}"
                            )
                            st.caption(citation["snippet"])
                else:
                    st.caption("No source citations were returned for this answer.")

                chunks = answer.get("retrieved_chunks", [])
                if chunks:
                    with st.expander(f"View {len(chunks)} retrieved passages"):
                        for chunk in chunks:
                            st.markdown(
                                f"**{chunk['document_id']} · Page {chunk['page_number']}** "
                                f"— {chunk['retrieval_source']} · score {chunk['score']:.3f}"
                            )
                            st.write(chunk["text"])

        st.divider()
        st.subheader("Your documents")
        if docs:
            recent_docs = pd.DataFrame(docs).head(5)
            st.dataframe(
                recent_docs[
                    ["filename", "patient_id", "document_type", "page_count", "created_at"]
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Showing the five most recently added documents. Open Documents for the full library.")
        else:
            st.info("Your library is empty. Upload a PDF or load sample documents from Developer tools.")

    # ------------------------------------------------------------------
    # Tab 2: Document management
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Document library")
        st.caption("Search, inspect, and review parsed pages from your indexed PDFs.")
        if docs:
            search_text = st.text_input(
                "Filter by filename, document ID, or patient ID",
                placeholder="Type to filter documents...",
            )
            filtered_docs = [
                doc
                for doc in docs
                if search_text.casefold()
                in " ".join(
                    str(doc.get(key, "")) for key in ("filename", "document_id", "patient_id")
                ).casefold()
            ]
            st.dataframe(
                pd.DataFrame(filtered_docs),
                use_container_width=True,
                hide_index=True,
            )

            if filtered_docs:
                labels = {
                    d["document_id"]: f"{d['filename']} · {d['document_id']}"
                    for d in filtered_docs
                }
                selected_id = st.selectbox(
                    "Inspect document",
                    options=list(labels),
                    format_func=lambda document_id: labels[document_id],
                )
                if selected_id:
                    detail = api_get(f"/documents/{selected_id}")
                    doc_obj = detail["document"]
                    info_cols = st.columns(4)
                    info_cols[0].metric("Type", doc_obj["document_type"])
                    info_cols[1].metric("Patient", doc_obj.get("patient_id") or "Unknown")
                    info_cols[2].metric("Pages", doc_obj["page_count"])
                    info_cols[3].metric("OCR pages", doc_obj.get("ocr_pages", 0))
                    if doc_obj["is_duplicate"]:
                        st.warning(f"Duplicate of {doc_obj.get('duplicate_of')}")
                    for p in doc_obj["pages"]:
                        with st.expander(
                            f"Page {p['page_number']} · "
                            f"{'OCR' if p['ocr_used'] else 'Embedded text'} · "
                            f"{p['char_count']} characters"
                        ):
                            st.text(p["text"] or "[No selectable text extracted]")
            else:
                st.info("No documents match this filter.")
        else:
            st.info("No documents have been added yet.")

    # ------------------------------------------------------------------
    # Tab 3: Structured Extraction & Conflicts
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Structured Field Extraction & Cross-Document Conflict Detection")
        docs = api_get("/documents").get("documents", [])
        if not docs:
            st.info("No documents ingested yet. Click 'Bootstrap Synthetic Dataset' in the sidebar.")
        else:
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                ext_doc_id = st.selectbox(
                    "Select Document",
                    options=[d["document_id"] for d in docs],
                    key="ext_doc_select",
                )
            with c2:
                ext_method = st.selectbox(
                    "Extraction Method",
                    options=["structured_llm", "prompt_llm", "regex"],
                )
            with c3:
                run_ext = st.button("Run Extraction & Validation", type="primary")

            if run_ext and ext_doc_id:
                res = api_post("/extract", json_body={"document_id": ext_doc_id, "method": ext_method})
                st.session_state["last_extraction"] = res

            detail = api_get(f"/documents/{ext_doc_id}")
            ext_data = st.session_state.get("last_extraction")
            if ext_data and ext_data["extraction"]["document_id"] == ext_doc_id:
                fields = ext_data["extraction"]["fields"]
                validation = ext_data["validation"]
            elif detail.get("latest_extraction"):
                fields = detail["latest_extraction"]["fields"]
                validation = detail["latest_extraction"]["validation"]
            else:
                fields = None
                validation = None

            if fields:
                rows = []
                for fname, fobj in fields.items():
                    rows.append(
                        {
                            "Field": fname,
                            "State": fobj["state"],
                            "Value": fobj.get("value") or "—",
                            "Page": fobj.get("page_number") or "—",
                            "Evidence": fobj.get("evidence") or "—",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            if validation:
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    if validation["is_valid"]:
                        st.success("Validation Passed: All required fields present and verified.")
                    else:
                        st.warning(f"Missing fields: {validation['missing_fields']}")
                with col_v2:
                    st.write("**Normalized Dates:**", validation.get("normalized_dates", {}))
                    st.write("**Evidence Verified:**", validation.get("evidence_verified", {}))

                if validation.get("issues"):
                    st.write("**Validation Issues:**")
                    st.dataframe(pd.DataFrame(validation["issues"]), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Cross-Document Patient Conflicts")
        conflicts_payload = api_get("/conflicts")
        conflicts = conflicts_payload.get("conflicts", [])
        if conflicts:
            st.error(f"Detected {len(conflicts)} cross-document conflict(s)!")
            st.dataframe(pd.DataFrame(conflicts), use_container_width=True, hide_index=True)
        else:
            st.info("No cross-document conflicts detected across extracted patient records.")

    # ------------------------------------------------------------------
    # Tab 4: Evaluation Dashboard
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Independent Evaluation Benchmark")
        ev_c1, ev_c2, ev_c3, ev_c4 = st.columns(4)
        with ev_c1:
            max_q = st.slider("Benchmark Questions", min_value=10, max_value=60, value=60)
        with ev_c2:
            eval_k = st.slider("Evaluation Top-K", min_value=1, max_value=10, value=5)
        with ev_c3:
            ext_eval_method = st.selectbox(
                "Extraction Baseline",
                options=["structured_llm", "prompt_llm", "regex"],
            )
        with ev_c4:
            execution_mode = st.selectbox(
                "LLM Execution",
                options=["offline", "live"],
                help="Live mode sends synthetic benchmark content to configured providers and may incur costs.",
            )

        if execution_mode == "live":
            if health["live_llm_available"]:
                st.warning("Live mode calls configured providers using synthetic benchmark documents.")
            else:
                st.error("Live mode is unavailable: configure an LLM provider API key first.")

        if st.button(
            "Run Full Benchmark Evaluation",
            type="primary",
            disabled=execution_mode == "live" and not health["live_llm_available"],
        ):
            with st.spinner(f"Running {execution_mode} retrieval, QA, and extraction benchmarks..."):
                summary = api_post(
                    "/evaluate",
                    json_body={
                        "retrieval_modes": ["bm25", "dense", "hybrid", "hybrid_rerank"],
                        "top_k": eval_k,
                        "max_questions": max_q,
                        "run_extraction_eval": True,
                        "extraction_method": ext_eval_method,
                        "execution_mode": execution_mode,
                    },
                )
            st.success(
                f"Completed {summary['execution_mode']} evaluation run `{summary['run_id']}`"
            )

        runs_resp = api_get("/evaluation/results")
        runs = runs_resp.get("results", [])
        if not runs:
            st.info("No evaluation runs recorded yet. Click 'Run Full Benchmark Evaluation' above.")
        else:
            latest = runs[0]
            st.write(
                f"**Latest Run:** `{latest['run_id']}` | "
                f"Mode: `{latest.get('execution_mode', 'offline')}` | "
                f"Model: `{latest['model_used']}`"
            )

            if latest.get("extraction_metrics"):
                em = latest["extraction_metrics"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Extraction F1", f"{em['overall_f1']:.3f}")
                m2.metric("State Accuracy", f"{em['state_accuracy']:.3f}")
                m3.metric("Evidence Accuracy", f"{em['evidence_accuracy']:.3f}")
                m4.metric("Evaluated Docs", em["num_documents"])

            st.write("**Retrieval Metrics**")
            st.dataframe(pd.DataFrame(latest["retrieval_metrics"]), use_container_width=True, hide_index=True)

            st.write("**Answer Quality & Operational Metrics**")
            st.dataframe(pd.DataFrame(latest["answer_metrics"]), use_container_width=True, hide_index=True)

            provider_metrics = latest.get("provider_metrics", {})
            with st.expander("LLM Provider Usage"):
                st.json(provider_metrics)

            failures = latest.get("failure_cases", [])
            with st.expander(f"Failure Analysis ({len(failures)} cases)"):
                if failures:
                    st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
                else:
                    st.success("Zero failure cases in this run!")

    # ------------------------------------------------------------------
    # Tab 5: Retrieval Experiment Comparison
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Architecture Comparison: BM25 vs Dense vs Hybrid RRF vs Hybrid + Rerank")
        runs = api_get("/evaluation/results").get("results", [])
        if not runs:
            st.info("Run an evaluation in Tab 4 to visualize architecture comparisons.")
        else:
            latest = runs[0]
            df_ret = pd.DataFrame(latest["retrieval_metrics"])
            df_ans = pd.DataFrame(latest["answer_metrics"])

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                df_ret_melt = df_ret.melt(
                    id_vars=["mode"],
                    value_vars=["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"],
                    var_name="metric",
                    value_name="score",
                )
                fig1 = px.bar(
                    df_ret_melt,
                    x="mode",
                    y="score",
                    color="metric",
                    barmode="group",
                    title="Retrieval Metrics by Architecture",
                    range_y=[0, 1.05],
                )
                st.plotly_chart(fig1, use_container_width=True)

            with col_p2:
                df_ans_melt = df_ans.melt(
                    id_vars=["mode"],
                    value_vars=["exact_match", "token_f1", "faithfulness", "citation_accuracy", "abstention_accuracy"],
                    var_name="metric",
                    value_name="score",
                )
                fig2 = px.bar(
                    df_ans_melt,
                    x="mode",
                    y="score",
                    color="metric",
                    barmode="group",
                    title="Answer Quality Metrics by Architecture",
                    range_y=[0, 1.05],
                )
                st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
