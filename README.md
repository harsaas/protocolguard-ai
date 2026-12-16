# ProtocolGuard AI

ProtocolGuard AI is a local biopharma discovery assistant built with Streamlit,
LangGraph, FastMCP, ChromaDB, PubChem, and OpenAI structured output.

The MCP server exposes two tools:

- `search_pubmed_literature`: searches indexed literature in ChromaDB
- `fetch_pubchem_compound`: fetches molecular properties from PubChem

## Setup (Windows)

Use Python 3.10:

```powershell
py -3.10 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set an OpenAI API key in the current PowerShell session:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

Alternatively, place `OPENAI_API_KEY=...` in a local `.env` file at the
repository root.

## Index Literature

Place PDFs in `data/raw_pdfs/`, then run:

```powershell
python scripts/ingest_pdf.py
```

The script can also fetch open-access Europe PMC records and stores vector data
in `data/vector_store/`. If no records are available, the literature search will
return an empty-collection error.

## Run the Streamlit Dashboard

From the project root:

```powershell
python -m streamlit run src/app.py
```

Enter a compound name and select **Initiate Evaluation Loop**. The dashboard
runs the MCP server through stdio, executes the LangGraph biologist, chemist,
and safety nodes, and displays literature, molecular, and compliance results.

## Run the Agent Directly

```powershell
python src/agents/agent.py
```

By default, the direct entrypoint analyzes Metformin. The MCP server is in
`src/mcp_server.py`, and the stdio client is configured in
`src/agents/agent.py`.

## MCP Transport

The project uses stdio for local subprocess access:

```python
mcp.run(transport="stdio")
```

Use Streamable HTTP only when the MCP server must run remotely and accept
network access.
