import httpx
import chromadb
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ProtocolGuard-Bio-MCP")

chroma_client = chromadb.PersistentClient(path="./data/vector_store")
collection = chroma_client.get_or_create_collection(name="pubmed_papers")

PUBCHEM_PUG_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

@mcp.tool()
async def fetch_pubchem_compound(compound_name: str) -> dict:
    """
    Fetch molecular formula, weight, canonical SMILES, XLogP, and CID from PubChem PUG REST API.
    """
    props = "MolecularFormula,MolecularWeight,CanonicalSMILES,XLogP"
    url = f"{PUBCHEM_PUG_BASE_URL}/compound/name/{compound_name}/property/{props}/JSON"

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return {"error": f"Compound '{compound_name}' not found on PubChem (HTTP {resp.status_code})."}

        prop_record = resp.json()["PropertyTable"]["Properties"][0]
        return {
            "cid": prop_record.get("CID"),
            "formula": prop_record.get("MolecularFormula"),
            "molecular_weight": prop_record.get("MolecularWeight"),
            "smiles": prop_record.get("CanonicalSMILES"),
            "xlogp": prop_record.get("XLogP"),
        }

@mcp.tool()
def search_pubmed_literature(query: str, top_k: int = 4) -> list[dict]:
    """
    Semantic search over locally indexed Europe PMC & PDF literature stored in ChromaDB.
    """
    total_docs = collection.count()
    if total_docs == 0:
        return [{"error": "ChromaDB collection is empty. Run `python scripts/ingest_pdfs.py` first."}]

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, total_docs),
        include=["documents", "metadatas"],
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    return [
        {
            "excerpt": doc,
            "source": meta.get("source", "ChromaDB_Local"),
            "chunk_type": meta.get("chunk_type", "narrative"),
        }
        for doc, meta in zip(documents, metadatas)
    ]

if __name__ == "__main__":
    mcp.run(transport="stdio")
