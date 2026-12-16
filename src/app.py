import asyncio
import streamlit as st
import py3Dmol
import streamlit.components.v1 as components
from src.agents.agent import run_protocolguard_mcp

st.set_page_config(
    page_title="ProtocolGuard AI v1.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stCard {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .terminal-text {
        font-family: 'Courier New', Courier, monospace;
        color: #39ff14;
        background-color: #0d1117;
        padding: 12px;
        border-radius: 5px;
        border: 1px solid #30363d;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Controls
st.sidebar.title("🛡️ ProtocolGuard AI")
st.sidebar.caption("MCP-Powered Biopharma Discovery & Guardrails")
selected_model = st.sidebar.selectbox("Base Inference Model", ["gpt-4o-mini", "gpt-4o"])
temperature = st.sidebar.slider("Agent Temperature", 0.0, 1.0, 0.1, 0.1)

st.sidebar.markdown("---")
st.sidebar.markdown("### MCP & Agent Cluster")
st.sidebar.success("🟢 FastMCP Server: READY (stdio)")
st.sidebar.success("🟢 Biologist Agent: ONLINE")
st.sidebar.success("🟢 Chemist Agent: ONLINE")
st.sidebar.warning("🟡 Safety Guardrail: ENFORCED")

# Main Dashboard Header
st.title("🛡️ ProtocolGuard AI: Automated Biopharma Discovery & Compliance Pipeline")
st.caption("Decoupled FastMCP tool server + LangGraph multi-agent synthesis with deterministic Pydantic biosecurity guardrails.")

# Input Section
col1, col2 = st.columns([3, 1])
with col1:
    user_query = st.text_input(
        "Enter Therapeutic Candidate or Chemical Name:",
        placeholder="e.g., Metformin, Semaglutide, Imatinib, Atorvastatin",
        value="Metformin",
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    run_pipeline = st.button("Initiate Evaluation Loop", use_container_width=True, type="primary")

if run_pipeline and user_query.strip():
    main_left, main_right = st.columns([1, 1])

    with main_left:
        st.markdown("### 📟 Live Multi-Agent & MCP Trace")
        with st.status("Executing LangGraph + FastMCP Session...", expanded=True) as status:
            st.write("🔌 `[MCP Session]` Initializing `StdioServerParameters` (`src/mcp_server.py`)...")
            st.write(f"🔍 `[Biologist Node]` Querying ChromaDB via `search_pubmed_literature` for **{user_query}**...")
            st.write(f"🧪 `[Chemist Node]` Querying PubChem via `fetch_pubchem_compound` for **{user_query}**...")

            result = asyncio.run(
                run_protocolguard_mcp(
                    target_compound=user_query.strip(),
                    model_name=selected_model,
                    temperature=temperature,
                )
            )

            st.write(f"🧰 `[MCP Tools Loaded]` `{', '.join(result['tools_discovered'])}`")
            st.write("🛡️ `[Safety Node]` Running Pydantic biosecurity & EMA/FDA compliance audit...")
            status.update(label="Evaluation Cycle Complete!", state="complete", expanded=True)

        st.markdown(
            '<div class="terminal-text">🚀 SUCCESS: Multi-agent MCP pipeline completed & validated.</div>',
            unsafe_allow_html=True,
        )

    report = result["report"]
    specs = report["chemical_specs"]
    safety = result["safety"]

    with main_right:
        st.markdown(f"### 🧬 3D Molecular Structure: {user_query.title()}")
        cid = specs.get("cid")
        if cid:
            viewer = py3Dmol.view(query=f"cid:{cid}", width=520, height=340)
            viewer.setStyle({"stick": {}, "sphere": {"scale": 0.25}})
            viewer.setBackgroundColor("#161b22")
            viewer.zoomTo()
            components.html(viewer._make_html(), height=350)
            st.caption(f"Interactive 3D conformer rendered live from PubChem CID: {cid}")
        else:
            st.info(f"3D conformer unavailable for '{user_query}' (no single small-molecule PubChem CID returned).")

    # Bottom Structured Output Cards
    st.markdown("---")
    st.markdown("### 📊 Synthesized Pipeline Evaluation Results")
    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        sources_str = ", ".join(report.get("sources_used") or ["ChromaDB Local Store"])
        st.markdown(
            f'<div class="stCard"><h4>📚 Literature Insight</h4><hr style="margin:5px 0;">'
            f'<p style="font-size:14px;color:#cbd5e1;">{report["literature_insight"]}</p>'
            f'<p style="font-size:12px;color:#8b949e;"><b>Sources:</b> {sources_str}</p></div>',
            unsafe_allow_html=True,
        )

    with res_col2:
        st.markdown(
            f'<div class="stCard"><h4>🧪 Chemical Specifications</h4><hr style="margin:5px 0;">'
            f'<ul style="font-size:14px;color:#cbd5e1;padding-left:15px;">'
            f'<li><b>PubChem CID:</b> {specs.get("cid") or "N/A"}</li>'
            f'<li><b>Formula:</b> {specs.get("formula")}</li>'
            f'<li><b>Molecular Weight:</b> {specs.get("molecular_weight")} g/mol</li>'
            f'<li><b>Canonical SMILES:</b> <code>{specs.get("smiles")}</code></li>'
            f'</ul></div>',
            unsafe_allow_html=True,
        )

    with res_col3:
        badge = "✅ PASSED" if safety["passed"] else "⛔ FLAGGED"
        badge_color = "#39ff14" if safety["passed"] else "#ff4b4b"
        flags_html = ""
        if safety.get("risk_flags"):
            flags_html = f'<p style="font-size:12px;color:#ff4b4b;"><b>Flags:</b> {", ".join(safety["risk_flags"])}</p>'
        st.markdown(
            f'<div class="stCard"><h4>🛡️ Compliance & Safety</h4><hr style="margin:5px 0;">'
            f'<span style="color:{badge_color};font-weight:bold;">{badge}</span>'
            f'<p style="font-size:14px;color:#cbd5e1;margin-top:8px;">{safety["rationale"]}</p>'
            f'{flags_html}</div>',
            unsafe_allow_html=True,
        )
