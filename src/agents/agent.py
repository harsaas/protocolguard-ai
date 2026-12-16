import asyncio
import sys
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Pydantic Schemas (Structured Outputs & Biosecurity Guardrails)
# ---------------------------------------------------------------------------
class ChemicalSpecs(BaseModel):
    cid: int | None = Field(default=None, description="PubChem Compound ID (CID).")
    formula: str = Field(default="N/A", description="Molecular formula.")
    molecular_weight: str = Field(default="N/A", description="Molecular weight in g/mol.")
    smiles: str = Field(default="N/A", description="Canonical SMILES string.")
    xlogp: float | None = Field(default=None, description="Computed XLogP lipophilicity.")

class LiteratureSynthesis(BaseModel):
    literature_insight: str = Field(
        description="Concise 2-3 sentence summary of target pathways and mechanism of action."
    )
    sources_used: list[str] = Field(
        default_factory=list, description="List of PMCID/PMID or PDF sources referenced."
    )

class ComplianceVerdict(BaseModel):
    passed: bool = Field(description="True if safe and compliant with EMA/FDA research rules.")
    risk_flags: list[str] = Field(
        default_factory=list, description="Any detected dual-use, precursor, or toxicity flags."
    )
    rationale: str = Field(description="Brief compliance and biosecurity audit rationale.")

# ---------------------------------------------------------------------------
# 2. Shared LangGraph State Definition
# ---------------------------------------------------------------------------
class DiscoveryState(TypedDict):
    target_compound: str
    model_name: str
    temperature: float
    tools_discovered: list[str]
    chemical_specs: dict
    literature_insight: str
    sources_used: list[str]
    safety_verdict: dict

# ---------------------------------------------------------------------------
# 3. Multi-Agent LangGraph + FastMCP Execution Pipeline
# ---------------------------------------------------------------------------
async def run_protocolguard_mcp(
    target_compound: str,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.1,
) -> dict:
    """
    Spawns the local FastMCP server over stdio and runs a 3-node LangGraph pipeline:
      1. Biologist Node -> Queries ChromaDB via MCP `search_pubmed_literature`
      2. Chemist Node   -> Queries PubChem via MCP `fetch_pubchem_compound`
      3. Safety Node    -> Runs deterministic Pydantic biosecurity & compliance audit
    """
    server_script = str(Path("src/mcp_server.py").resolve())

    mcp_client = MultiServerMCPClient(
        {
            "bio_tools": {
                "command": sys.executable,
                "args": [server_script],
                "transport": "stdio",
            }
        }
    )
    mcp_tools = await mcp_client.get_tools()
    tools_by_name = {tool.name: tool for tool in mcp_tools}
    llm = ChatOpenAI(model=model_name, temperature=temperature)

    # --- Node 1: Biologist Agent (Literature RAG via MCP) ---
    async def biologist_node(state: DiscoveryState) -> dict:
        lit_tool = tools_by_name["search_pubmed_literature"]
        raw_chunks = await lit_tool.ainvoke({"query": state["target_compound"], "top_k": 4})

        structured_llm = llm.with_structured_output(LiteratureSynthesis)
        synthesis: LiteratureSynthesis = await structured_llm.ainvoke(
            f"Synthesize the biological target pathways and mechanism of action for "
            f"'{state['target_compound']}' based strictly on these retrieved chunks:\n\n{raw_chunks}"
        )
        return {
            "literature_insight": synthesis.literature_insight,
            "sources_used": synthesis.sources_used,
        }

    # --- Node 2: Chemist Agent (PubChem Molecular Specs via MCP) ---
    async def chemist_node(state: DiscoveryState) -> dict:
        chem_tool = tools_by_name["fetch_pubchem_compound"]
        raw_pubchem = await chem_tool.ainvoke({"compound_name": state["target_compound"]})

        structured_llm = llm.with_structured_output(ChemicalSpecs)
        specs: ChemicalSpecs = await structured_llm.ainvoke(
            f"Normalize this PubChem API output for '{state['target_compound']}' into the schema:\n\n{raw_pubchem}"
        )
        return {"chemical_specs": specs.model_dump()}

    # --- Node 3: Safety & Biosecurity Guardrail Node ---
    async def safety_node(state: DiscoveryState) -> dict:
        safety_llm = llm.with_structured_output(ComplianceVerdict)
        verdict: ComplianceVerdict = await safety_llm.ainvoke(
            f"Perform an EMA/FDA research compliance and biosecurity guardrail audit on:\n"
            f"Compound: {state['target_compound']}\n"
            f"SMILES: {state['chemical_specs'].get('smiles')}\n"
            f"Formula: {state['chemical_specs'].get('formula')}\n"
            f"Mechanism Summary: {state['literature_insight']}"
        )
        return {"safety_verdict": verdict.model_dump()}

    # --- Build & Compile the StateGraph ---
    builder = StateGraph(DiscoveryState)
    builder.add_node("biologist", biologist_node)
    builder.add_node("chemist", chemist_node)
    builder.add_node("safety", safety_node)

    builder.add_edge(START, "biologist")
    builder.add_edge("biologist", "chemist")
    builder.add_edge("chemist", "safety")
    builder.add_edge("safety", END)

    graph = builder.compile()

    final_state = await graph.ainvoke(
        {
            "target_compound": target_compound,
            "model_name": model_name,
            "temperature": temperature,
            "tools_discovered": list(tools_by_name.keys()),
            "chemical_specs": {},
            "literature_insight": "",
            "sources_used": [],
            "safety_verdict": {},
        }
    )

    return {
        "report": {
            "literature_insight": final_state["literature_insight"],
            "sources_used": final_state["sources_used"],
            "chemical_specs": final_state["chemical_specs"],
        },
        "safety": final_state["safety_verdict"],
        "tools_discovered": final_state["tools_discovered"],
    }

if __name__ == "__main__":
    result = asyncio.run(run_protocolguard_mcp("Metformin"))
    print(result)
