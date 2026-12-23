import os
import re
import neo4j
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_neo4j import (
    Neo4jGraph,
    Neo4jVector,
    GraphCypherQAChain,
    LLMGraphTransformer,
)

# Load all API keys and Neo4j credentials automatically from .env
load_dotenv(override=True)

required_vars = [
    "OPENAI_API_KEY",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
]
missing = [var for var in required_vars if not os.getenv(var)]
if missing:
    raise EnvironmentError(f"Missing required variables in .env file: {', '.join(missing)}")

# Set to True on your first run to build the graph with the clean tuple schema.
# Set to False afterward to query AuraDB directly without re-running OpenAI extraction.
REBUILD_GRAPH = True

raw_uri = os.getenv("NEO4J_URI", "").strip()
BASE_NEO4J_URI = re.sub(r"^neo4j\+s(sc)?://", "neo4j://", raw_uri)
SSC_NEO4J_URI = re.sub(r"^neo4j(\+s(sc)?)?://", "neo4j+ssc://", raw_uri)

NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "").strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "").strip()
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "").strip()

DRIVER_CONFIG = {
    "encrypted": True,
    "trusted_certificates": neo4j.TrustAll(),
}

INPUT_FILE = "Government_schemes.txt"

# Initialize OpenAI LLM and OpenAI Embedding Model (uses OPENAI_API_KEY from .env)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# ==========================================
# 1. DOCUMENT UPLOAD / LOCAL FILE INGESTION
# ==========================================
def load_and_chunk_text_file(file_path: str) -> list[Document]:
    """Reads Government_schemes.txt and splits it cleanly by all 15 Schemes."""
    print(f"[1/4] Reading local document: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find '{file_path}' in {os.getcwd()}")

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    lines = [line.replace("**", "").strip() for line in raw_text.splitlines() if line.strip()]
    cleaned_text = "\n".join(lines)

    sections = re.split(r"(?=SCHEME\s+NO\.?\s*\d+)", cleaned_text, flags=re.IGNORECASE)
    documents = []
    for idx, sec in enumerate(sections):
        if re.search(r"SCHEME\s+NO\.?\s*\d+", sec, flags=re.IGNORECASE):
            documents.append(
                Document(
                    page_content=sec,
                    metadata={"source": file_path, "chunk_id": f"scheme_{idx}"},
                )
            )
    print(f"      Loaded {len(documents)} scheme sections from {file_path}.")
    return documents

# ==========================================
# 2. ENTITY EXTRACTION & RELATIONSHIP MAPPING
# ==========================================
def extract_graph_documents(docs: list[Document]):
    """Extracts clean, directional entities and relationships using tuple constraints."""
    print("[2/4] Extracting entities and relationships using OpenAI...")

    allowed_nodes = [
        "Scheme",
        "District",
        "Region",
        "Work",
        "Subsidy",
        "Eligibility",
        "Officer",
    ]

    # Enforces exact (Source, RELATIONSHIP, Target) directions
    allowed_relationships = [
        ("Scheme", "COVERED_IN", "District"),
        ("Scheme", "INCLUDES_REGION", "Region"),
        ("Region", "LOCATED_IN", "District"),
        ("Scheme", "INCLUDES_WORK", "Work"),
        ("Scheme", "OFFERS_SUBSIDY", "Subsidy"),
        ("Scheme", "ELIGIBLE_FOR", "Eligibility"),
        ("Scheme", "MANAGED_BY", "Officer"),
    ]

    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=allowed_nodes,
        allowed_relationships=allowed_relationships,
        strict_mode=True,
        additional_instructions=(
            "Extract each individual district as its own separate District node (e.g. 'Salem', 'Dharmapuri', 'Chennai'). "
            "Extract specific hills, river catchments, reservoirs, and sub-basins as Region nodes "
            "(e.g. 'Kalrayan Hills', 'Shervarayan Hills', 'Upper Vellar', 'Swethanadhi', 'Mettur Catchment'). "
            "If a scheme says 'All Districts (Except Chennai)', create a District node for 'All Districts (Except Chennai)'."
        ),
    )

    graph_docs = transformer.convert_to_graph_documents(docs)
    print(f"      Extracted graph structures for {len(graph_docs)} scheme chunks.")
    return graph_docs

# ==========================================
# 3. STORE IN NEO4J AURADB + CREATE EMBEDDINGS
# ==========================================
def store_in_auradb_with_embeddings(graph: Neo4jGraph, graph_docs):
    """Stores nodes/edges in Neo4j AuraDB and generates OpenAI embeddings on entities."""
    print("[3/4] Storing entities and relationships in Neo4j AuraDB...")

    graph.query("MATCH (n) DETACH DELETE n")
    graph.add_graph_documents(
        graph_docs,
        baseEntityLabel=True,
        include_source=True,
    )
    graph.refresh_schema()

    print("      Generating OpenAI embeddings and building Vector Index in AuraDB...")
    vector_index = Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=SSC_NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
        index_name="scheme_entity_embeddings",
        node_label="__Entity__",
        text_node_properties=["id"],
        embedding_node_property="embedding",
    )

    print("      AuraDB Graph & Vector Index ready! Schema:")
    print(graph.schema)
    return vector_index

# ==========================================
# 4. TERMINAL Q&A (CUSTOM CYPHER ONLY)
# ==========================================
CYPHER_GENERATION_TEMPLATE = """Task: Generate a Cypher statement to query a Neo4j graph database.
Instructions:
Use ONLY the exact node labels and relationship types provided in the Schema below.

CRITICAL RULES TO PREVENT EMPTY RESULTS:
1. Always use case-insensitive `CONTAINS` for string filtering: `WHERE toLower(n.id) CONTAINS toLower('keyword')`. Never use exact `=`.
2. Always use `OPTIONAL MATCH` for secondary hops (such as Region, Work, Subsidy, Eligibility, Officer) so schemes are NOT dropped if one detail is missing.
3. For district queries, check schemes linked EITHER directly to District OR through Region:
   MATCH (s:Scheme)
   OPTIONAL MATCH (s)-[:COVERED_IN]->(d:District)
   OPTIONAL MATCH (s)-[:INCLUDES_REGION]->(r:Region)-[:LOCATED_IN]->(d2:District)
   WHERE toLower(coalesce(d.id, '')) CONTAINS 'keyword' OR toLower(coalesce(d2.id, '')) CONTAINS 'keyword'
4. Return distinct, readable properties (`s.id`, `d.id`, `r.id`, `w.id`, `sub.id`, etc.) with clear aliases.

Schema:
{schema}

The question is:
{question}"""

cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template=CYPHER_GENERATION_TEMPLATE,
)

def run_terminal_qa(graph: Neo4jGraph, vector_index: Neo4jVector):
    """Queries Neo4j AuraDB using Custom Cypher traversal."""
    print("\n[4/4] Knowledge Graph Ready! Ask questions below (type 'exit' to quit).\n")

    cypher_chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        cypher_prompt=cypher_prompt,
        verbose=True,
        allow_dangerous_requests=True,
        return_intermediate_steps=True,
    )

    while True:
        user_question = input("Ask a question > ").strip()
        if not user_question:
            continue
        if user_question.lower() in {"exit", "quit"}:
            print("Exiting...")
            break

        try:
            # Show top semantic matches from AuraDB Vector Index for reference
            similar_entities = vector_index.similarity_search(user_question, k=3)
            matched_nodes = [doc.page_content.strip() for doc in similar_entities]

            # Execute Custom Cypher QA Chain
            result = cypher_chain.invoke({"query": user_question})

            print("\n--- Top Matched Entities (OpenAI Embeddings) ---")
            print(matched_nodes)
            print("\n--- Retrieved Graph Relationships (Custom Cypher) ---")
            print(result["intermediate_steps"][1]["context"])
            print("\n--- Final Answer ---")
            print(result["result"])
            print("-" * 55 + "\n")
        except Exception as e:
            print(f"Query error: {e}\n")

if __name__ == "__main__":
    aura_graph = Neo4jGraph(
        url=BASE_NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
        driver_config=DRIVER_CONFIG,
    )

    if REBUILD_GRAPH:
        docs = load_and_chunk_text_file(INPUT_FILE)
        graph_docs = extract_graph_documents(docs)
        vector_store = store_in_auradb_with_embeddings(aura_graph, graph_docs)
    else:
        print("[1/2] Connecting to existing Neo4j AuraDB graph and vector index...")
        aura_graph.refresh_schema()
        vector_store = Neo4jVector.from_existing_index(
            embedding=embeddings,
            url=SSC_NEO4J_URI,
            username=NEO4J_USERNAME,
            password=NEO4J_PASSWORD,
            database=NEO4J_DATABASE,
            index_name="scheme_entity_embeddings",
        )

    run_terminal_qa(aura_graph, vector_store)
