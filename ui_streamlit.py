
import streamlit as st
import requests
import os

API = f"http://{os.getenv('ZK_HOST','127.0.0.1')}:{os.getenv('ZK_PORT','8088')}"
SUMMARY_MAX_LENGTH = int(os.getenv('ZK_SUMMARY_MAX_LENGTH', '280'))

# ---- Strategy configuration ----

STRATEGIES = {
    "Hybrid (FTS + Vector)": {
        "key": "hybrid",
        "endpoint": "/search",
        "method": "GET",
    },
    "Corrective (CRAG)": {
        "key": "crag",
        "endpoint": "/search/corrective",
        "method": "GET",
    },
    "Adaptive": {
        "key": "adaptive",
        "endpoint": "/search/adaptive",
        "method": "GET",
    },
    "Graph Traversal": {
        "key": "graph",
        "endpoint": "/search/graph",
        "method": "GET",
    },
    "Agentic (Iterative)": {
        "key": "agentic",
        "endpoint": "/search/agentic",
        "method": "POST",
    },
}


# ---- Result renderers ----

def _render_hybrid_results(results):
    if not results:
        st.info("No results found.")
        return
    st.caption(f"Found {len(results)} results")
    for item in results:
        with st.container():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{item['id']}** — {item['title']}")
            with col2:
                score = item.get("score", 0)
                badge_color = "green" if score > 0.7 else "orange" if score > 0.4 else "gray"
                st.markdown(
                    f"<span style='background:{badge_color};color:white;padding:2px 8px;"
                    f"border-radius:4px;font-size:12px;'>{score:.3f}</span>",
                    unsafe_allow_html=True,
                )
            if item.get("snippet"):
                st.markdown(item["snippet"], unsafe_allow_html=True)
            if item.get("summary"):
                st.caption(item["summary"][:200])
        st.divider()


def _render_crag_results(data):
    attempts = data.get("attempts", 0)
    corrected = data.get("corrected", False)
    grades = data.get("grades", [])
    results = data.get("results", [])

    if corrected:
        st.warning(f"Query was corrected after {attempts} attempt(s). "
                   "Results are from a reformulated query.")
    else:
        st.success(f"Results found in {attempts} attempt(s) — no correction needed.")

    if not results:
        st.info("No results found.")
        return

    st.caption(f"{len(results)} results (grades available for {len(grades)})")

    for i, item in enumerate(results):
        with st.container():
            col1, col2, col3 = st.columns([4, 1, 1])
            with col1:
                st.markdown(f"**{item['id']}** — {item['title']}")
            with col2:
                score = item.get("score", 0)
                st.markdown(f"Score: `{score:.3f}`")
            with col3:
                if i < len(grades):
                    grade = grades[i]
                    icon = "✅" if grade.get("relevant") else "❌"
                    st.markdown(f"{icon} {grade.get('reason', '')}")
            if item.get("snippet"):
                st.markdown(item["snippet"], unsafe_allow_html=True)
        st.divider()


def _render_adaptive_results(data):
    complexity = data.get("complexity", "unknown")
    strategy_used = data.get("strategy", "unknown")
    results = data.get("results", [])

    col1, col2 = st.columns(2)
    with col1:
        complexity_color = {
            "simple": "green", "medium": "orange", "complex": "red"
        }.get(complexity, "gray")
        st.markdown(
            f"**Complexity:** "
            f"<span style='background:{complexity_color};color:white;padding:2px 8px;"
            f"border-radius:4px;font-size:12px;'>{complexity.upper()}</span>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(f"**Strategy used:** `{strategy_used}`")

    if not results:
        st.info("No results found.")
        return

    st.caption(f"{len(results)} results returned by adaptive pipeline")

    for item in results:
        with st.container():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{item['id']}** — {item['title']}")
            with col2:
                score = item.get("score", 0)
                st.markdown(f"Score: `{score:.3f}`")
            if item.get("snippet"):
                st.markdown(item["snippet"], unsafe_allow_html=True)
            if item.get("summary"):
                st.caption(item["summary"][:200])
        st.divider()


def _render_graph_results(data):
    seed_notes = data.get("seed_notes", [])
    traversed_notes = data.get("traversed_notes", [])
    graph_stats = data.get("graph_stats", {})
    context = data.get("context", "")

    col1, col2, col3 = st.columns(3)
    col1.metric("Nodes visited", graph_stats.get("nodes", 0))
    col2.metric("Edges traversed", graph_stats.get("edges", 0))
    col3.metric("Hops used", graph_stats.get("hops_used", 0))

    st.divider()

    if seed_notes:
        st.subheader("Seed Notes")
        for note in seed_notes:
            st.markdown(f"- **{note['id']}** — {note['title']}")

    if traversed_notes:
        st.subheader("Traversed Notes")
        seed_ids = {s["id"] for s in seed_notes}
        for note in traversed_notes:
            is_seed = note["id"] in seed_ids
            with st.container():
                prefix = "🌱" if is_seed else "🔗"
                st.markdown(f"{prefix} **{note['id']}** — {note['title']}")
                if note.get("summary"):
                    st.caption(note["summary"][:200])
                if note.get("body"):
                    with st.expander("Show body"):
                        st.markdown(note["body"][:500])
        st.divider()

    if context:
        with st.expander("Generated Context"):
            st.markdown(context)


def _render_agentic_results(data):
    iterations = data.get("iterations", 0)
    strategies_used = data.get("strategies_used", [])
    sufficient = data.get("sufficient", False)
    results = data.get("results", [])
    context = data.get("context", "")

    col1, col2, col3 = st.columns(3)
    col1.metric("Iterations", iterations)
    col2.metric("Strategies used", len(strategies_used))

    with col3:
        if sufficient:
            st.success("Sufficient results found")
        else:
            st.warning("Results may be incomplete")

    if strategies_used:
        st.subheader("Strategy Timeline")
        cols = st.columns(len(strategies_used))
        strat_colors = {"hybrid": "blue", "corrective": "orange", "graph": "green"}
        for i, (col, strat) in enumerate(zip(cols, strategies_used)):
            with col:
                strat_color = strat_colors.get(strat, "gray")
                st.markdown(
                    f"**Step {i+1}**  \n"
                    f"<span style='background:{strat_color};color:white;padding:2px 8px;"
                    f"border-radius:4px;font-size:11px;'>{strat}</span>",
                    unsafe_allow_html=True,
                )

    st.divider()

    if not results:
        st.info("No results found.")
        return

    st.caption(f"{len(results)} results collected across all iterations")
    for item in results:
        with st.container():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{item['id']}** — {item['title']}")
            with col2:
                score = item.get("score", 0)
                st.markdown(f"Score: `{score:.3f}`")
            if item.get("summary"):
                st.caption(item["summary"][:200])
        st.divider()

    if context:
        with st.expander("Generated Context"):
            st.markdown(context)


# ---- Callbacks ----

def _on_strategy_change():
    for key in ("search_results", "search_strategy"):
        st.session_state.pop(key, None)


# ---- Layout ----

st.title("🧠 Zettelkasten Assistant")

tab1, tab2, tab3, tab4 = st.tabs(["Create / Edit", "Search", "Import Document", "Links & CEQRC"])

with tab1:
    st.header("Create Note")
    title = st.text_input("Title")
    body = st.text_area("Body", height=200)

    # Summary field with character counter and auto-generation
    col1, col2 = st.columns([3, 1])
    with col1:
        summary = st.text_area("Summary (optional - will auto-generate if empty)",
                              height=80, max_chars=SUMMARY_MAX_LENGTH)
    with col2:
        char_count = len(summary) if summary else 0
        color = "red" if char_count > SUMMARY_MAX_LENGTH else "green"
        st.markdown(f"<p style='color: {color}; font-size: 12px;'>{char_count}/{SUMMARY_MAX_LENGTH} chars</p>",
                   unsafe_allow_html=True)

        if st.button("🤖 Generate Summary", help="Auto-generate summary from body text"):
            if body.strip():
                r = requests.post(f"{API}/generate-summary", json={"text": body})
                if r.ok:
                    summary = r.json()["summary"]
                    st.rerun()

    tags = st.text_input("Tags (comma-separated)")

    if st.button("Create"):
        note_data = {
            "title": title,
            "body": body,
            "summary": summary,
            "tags": [t.strip() for t in tags.split(',') if t.strip()]
        }
        r = requests.post(f"{API}/notes", json=note_data)
        if r.ok:
            st.success(f"Created note {r.json()['id']}")
        else:
            st.error(r.text)

    st.header("Load / Update")
    nid = st.text_input("Note ID", key="nid_load")
    if st.button("Load"):
        r = requests.get(f"{API}/notes/{nid}")
        if r.ok:
            data = r.json()
            st.session_state["loaded_note"] = data
        else:
            st.error("Not found")
    if "loaded_note" in st.session_state:
        data = st.session_state["loaded_note"]
        new_title = st.text_input("Edit Title", value=data["title"])
        new_body = st.text_area("Edit Body", value=data["body"], height=200)

        # Summary editing with character counter
        col1, col2 = st.columns([3, 1])
        with col1:
            new_summary = st.text_area("Edit Summary",
                                     value=data.get("summary", ""),
                                     height=80, max_chars=SUMMARY_MAX_LENGTH)
        with col2:
            char_count = len(new_summary) if new_summary else 0
            color = "red" if char_count > SUMMARY_MAX_LENGTH else "green"
            st.markdown(f"<p style='color: {color}; font-size: 12px;'>{char_count}/{SUMMARY_MAX_LENGTH} chars</p>",
                       unsafe_allow_html=True)

            if st.button("🤖 Regenerate Summary", key="regen_summary", help="Auto-generate summary from current body text"):
                if new_body.strip():
                    r = requests.post(f"{API}/generate-summary", json={"text": new_body})
                    if r.ok:
                        new_summary = r.json()["summary"]
                        st.rerun()

        new_tags = st.text_input("Edit Tags", value=', '.join(data["tags"]))

        if st.button("Save Changes"):
            update_data = {
                "title": new_title,
                "body": new_body,
                "summary": new_summary,
                "tags": [t.strip() for t in new_tags.split(',') if t.strip()]
            }
            r = requests.put(f"{API}/notes/{data['id']}", json=update_data)
            st.success("Saved" if r.ok else r.text)

with tab2:
    st.header("Search")

    strategy_label = st.selectbox(
        "Search Strategy",
        options=list(STRATEGIES.keys()),
        index=0,
        on_change=_on_strategy_change,
        help="Choose the retrieval strategy for your query",
    )
    strategy = STRATEGIES[strategy_label]

    q = st.text_input("Query", value="", placeholder="Enter your search query...")
    tag = st.text_input("Tag filter (optional)")
    if strategy["key"] != "hybrid" and tag.strip():
        st.caption("Tag filter only applies to Hybrid strategy")

    # Default parameter values (survive collapsed expander)
    top_k = 10
    alpha = 0.5
    expand = True
    rerank = True
    max_attempts = 2
    crag_mode = "hybrid"
    max_hops = 3
    max_notes = 5
    max_iterations = 3

    with st.expander("Advanced Options", expanded=False):
        if strategy["key"] == "hybrid":
            top_k = st.slider("Top K results", min_value=1, max_value=50, value=10)
            alpha = st.slider("Alpha (vector weight)", min_value=0.0, max_value=1.0,
                              value=0.5, step=0.05,
                              help="0.0 = pure FTS, 1.0 = pure vector, 0.5 = balanced")
            expand = st.toggle("Expand query (multi-query)", value=True)
            rerank = st.toggle("LLM Re-rank", value=True)

        elif strategy["key"] == "crag":
            top_k = st.slider("Top K results", min_value=1, max_value=50, value=10)
            max_attempts = st.slider("Max correction attempts", min_value=1, max_value=5,
                                     value=2)
            crag_mode = st.selectbox("Base search mode", ["hybrid", "fts", "vector"],
                                     index=0)

        elif strategy["key"] == "adaptive":
            top_k = st.slider("Top K results", min_value=1, max_value=50, value=10)

        elif strategy["key"] == "graph":
            max_hops = st.slider("Max graph hops", min_value=1, max_value=5, value=3)
            max_notes = st.slider("Max notes to traverse", min_value=1, max_value=30, value=5)

        elif strategy["key"] == "agentic":
            top_k = st.slider("Top K results", min_value=1, max_value=50, value=5)
            max_iterations = st.slider("Max iterations", min_value=1, max_value=5, value=3)

    if st.button("Search", type="primary"):
        if not q.strip():
            st.warning("Please enter a query.")
        else:
            params = {"q": q.strip()}
            if tag.strip() and strategy["key"] == "hybrid":
                params["tag"] = tag.strip()

            # Merge strategy-specific params
            if strategy["key"] == "hybrid":
                params.update({"mode": "hybrid", "top_k": top_k,
                               "expand": expand, "rerank": rerank, "alpha": alpha})
            elif strategy["key"] == "crag":
                params.update({"top_k": top_k, "max_attempts": max_attempts,
                               "mode": crag_mode})
            elif strategy["key"] == "adaptive":
                params.update({"top_k": top_k})
            elif strategy["key"] == "graph":
                params.update({"max_hops": max_hops, "max_notes": max_notes})
            elif strategy["key"] == "agentic":
                params.update({"top_k": top_k, "max_iterations": max_iterations})

            url = f"{API}{strategy['endpoint']}"
            try:
                if strategy["method"] == "POST":
                    r = requests.post(url, params=params)
                else:
                    r = requests.get(url, params=params)

                if r.ok:
                    data = r.json()
                    # Normalize: hybrid returns a flat list, others return a dict
                    if strategy["key"] == "hybrid":
                        st.session_state["search_results"] = data
                    else:
                        st.session_state["search_results"] = data
                    st.session_state["search_strategy"] = strategy["key"]
                else:
                    st.error(f"Search failed: {r.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API server. Is it running?")

    # Result display (persists across reruns)
    if "search_results" in st.session_state:
        results = st.session_state["search_results"]
        strat = st.session_state["search_strategy"]

        renderers = {
            "hybrid": _render_hybrid_results,
            "crag": _render_crag_results,
            "adaptive": _render_adaptive_results,
            "graph": _render_graph_results,
            "agentic": _render_agentic_results,
        }
        renderers.get(strat, _render_hybrid_results)(results)

with tab3:
    st.header("Import Document")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "xlsx", "md", "txt", "csv"],
        accept_multiple_files=True,
        help="Supported: PDF, Word, Excel, Markdown, Text, CSV",
    )

    col_strat, col_lang, col_link = st.columns(3)
    with col_strat:
        strategy = st.selectbox(
            "Extraction Strategy",
            ["summary", "section", "atomic", "hierarchical", "qa"],
            index=0,
            help="summary: 1 note | section: 1/heading | atomic: 1/concept | hierarchical: summary+details | qa: Q&A pairs",
        )
    with col_lang:
        language = st.selectbox("Language", ["auto", "es", "en"], index=0)
    with col_link:
        link_mode = st.selectbox(
            "Link Mode", ["suggest", "auto_link", "full_auto"], index=0,
            help="suggest: review first | auto_link: best only | full_auto: all links",
        )

    with st.expander("Advanced Options"):
        max_chunks = st.slider("Max notes per document", 1, 100, 50)
        auto_embed = st.toggle("Auto-generate embeddings", value=True)

    if uploaded_files and st.button("Import", type="primary"):
        for f in uploaded_files:
            with st.status(f"Processing {f.name}...", expanded=True) as status:
                try:
                    r = requests.post(
                        f"{API}/ingest/upload-and-process",
                        files={"file": (f.name, f.getvalue(), f.type)},
                        params={"strategy": strategy, "language": language, "link_mode": link_mode},
                    )
                    if r.ok:
                        data = r.json()
                        st.write(f"**{f.name}**: {data['notes_created']} notes created")
                        for nid in data.get("note_ids", []):
                            st.write(f"  - `{nid}`")
                        # Show link suggestions
                        suggestions = data.get("link_suggestions", [])
                        if suggestions:
                            st.write(f"  {len(suggestions)} link suggestions found")
                            for s in suggestions[:10]:
                                st.write(f"  → {s['to']} ({s['type']}, conf={s['confidence']:.2f})")
                        status.update(label=f"{f.name}: done", state="complete")
                    else:
                        status.update(label=f"{f.name}: failed", state="error")
                        st.error(r.text)
                except Exception as e:
                    status.update(label=f"{f.name}: error", state="error")
                    st.error(str(e))

    # Recent imports
    st.divider()
    st.subheader("Recent Imports")
    try:
        r = requests.get(f"{API}/ingest/documents", params={"limit": 10})
        if r.ok:
            docs = r.json()
            if docs:
                for d in docs:
                    status_icon = {"completed": "✅", "processing": "⏳", "uploaded": "📤", "failed": "❌"}.get(d["status"], "?")
                    st.write(f"{status_icon} **{d['filename']}** — {d['status']} ({d['notes_created']} notes)")
            else:
                st.caption("No documents imported yet.")
    except Exception:
        st.caption("API not available")

with tab4:
    st.header("Backlinks & CEQRC")
    nid2 = st.text_input("Note ID", key="nid_bk")
    if st.button("Show Backlinks"):
        r = requests.get(f"{API}/notes/{nid2}/backlinks")
        st.write(r.json())
    if st.button("Run CEQRC (probe → crystallize → connect)"):
        r = requests.post(f"{API}/notes/{nid2}/ceqrc")
        st.write(r.json())
