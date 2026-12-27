
# ==========================================
# INSUREGRAPH AI
# Life Insurance Claims Decision Support
# ==========================================

import os
from pathlib import Path
import re
import fitz
from typing import TypedDict

import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import chromadb

from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

from langgraph.graph import StateGraph, START, END


# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="InsureGraph AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ InsureGraph AI")

st.subheader(
    "Intelligent Life Insurance Claims Decision Support"
)

st.write(
    "An AI-powered platform combining RAG, Knowledge Graphs, "
    "GraphRAG and LangGraph for evidence-linked insurance "
    "claims review."
)

st.divider()


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"

CHROMA_DIR = BASE_DIR / "chroma_db"
DOCUMENTS_DIR = BASE_DIR / "documents"


# ==========================================
# 3. LOAD INSURANCE DATASETS
# ==========================================

@st.cache_data
def load_datasets():

    customers = pd.read_csv(DATA_DIR / "customers.csv")

    policies = pd.read_csv(DATA_DIR / "policies.csv")

    riders = pd.read_csv(DATA_DIR / "riders.csv")

    claims = pd.read_csv(DATA_DIR / "claims.csv")

    return customers, policies, riders, claims


# ==========================================
# 4. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


# ==========================================
# 5. CONNECT CHROMADB
# ==========================================

@st.cache_resource

@st.cache_resource
def connect_chromadb(_model):

    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = chroma_client.get_or_create_collection(
        name="insurance_documents",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

    # Build the database only if it is empty
    if collection.count() == 0:

        pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(
                "No PDF documents found in the documents folder."
            )

        pdf_documents = []

        # Extract text from all PDF files
        for pdf_path in pdf_files:

            document = fitz.open(pdf_path)
            full_text = ""

            for page in document:
                full_text += page.get_text() + "\n"

            pdf_documents.append({
                "filename": pdf_path.name,
                "text": full_text
            })

            document.close()

        # Split extracted text into numbered sections
        chunks = []

        for item in pdf_documents:

            text = item["text"]

            heading_pattern = r"(?m)^\s*\d+\.\s+.+$"
            matches = list(re.finditer(heading_pattern, text))

            for i, match in enumerate(matches):

                start = match.start()

                if i + 1 < len(matches):
                    end = matches[i + 1].start()
                else:
                    end = len(text)

                section_text = text[start:end].strip()
                heading = match.group().strip()

                if section_text:
                    chunks.append({
                        "document_name": item["filename"],
                        "section_heading": heading,
                        "chunk_text": section_text
                    })

        if not chunks:
            raise ValueError(
                "No document chunks were extracted from the PDFs."
            )

        # Generate embeddings
        documents = [
            chunk["chunk_text"] for chunk in chunks
        ]

        embeddings = _model.encode(documents)

        embedding_vectors = embeddings.astype("float32").tolist()

        # Create IDs and metadata
        chunk_ids = [
            f"chunk_{i}" for i in range(len(chunks))
        ]

        metadatas = [
            {
                "document_name": chunk["document_name"],
                "section_heading": chunk["section_heading"]
            }
            for chunk in chunks
        ]

        # Store chunks in ChromaDB
        collection.upsert(
            ids=chunk_ids,
            embeddings=embedding_vectors,
            documents=documents,
            metadatas=metadatas
        )

    return chroma_client, collection

# ==========================================
# 6. CONNECT GEMINI
# ==========================================

@st.cache_resource

def connect_gemini():

    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Please configure it in Streamlit Secrets."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )

    return client



# ==========================================
# 7. BUILD KNOWLEDGE GRAPH
# ==========================================

def build_knowledge_graph(
    customers,
    policies,
    riders,
    claims
):

    graph = nx.DiGraph()

    # Customer nodes
    for _, row in customers.iterrows():

        customer_id = str(row["customer_id"])

        customer_node = "CUSTOMER_" + customer_id

        graph.add_node(
            customer_node,
            node_type="Customer",
            customer_id=customer_id,
            name=row["synthetic_display_name"]
        )

    # Policy nodes
    for _, row in policies.iterrows():

        policy_id = str(row["policy_id"])

        policy_node = "POLICY_" + policy_id

        graph.add_node(
            policy_node,
            node_type="Policy",
            policy_id=policy_id,
            policy_status=row["policy_status"]
        )

        customer_node = "CUSTOMER_" + str(row["customer_id"])

        if customer_node in graph:

            graph.add_edge(
                customer_node,
                policy_node,
                relationship="OWNS"
            )

    # Rider nodes
    for _, row in riders.iterrows():

        rider_id = str(row["rider_id"])

        rider_node = "RIDER_" + rider_id

        graph.add_node(
            rider_node,
            node_type="Rider",
            rider_id=rider_id,
            rider_status=row["rider_status"]
        )

        policy_node = "POLICY_" + str(row["policy_id"])

        if policy_node in graph:

            graph.add_edge(
                policy_node,
                rider_node,
                relationship="HAS_RIDER"
            )

    # Claim nodes
    for _, row in claims.iterrows():

        claim_id = str(row["claim_id"])

        claim_node = "CLAIM_" + claim_id

        graph.add_node(
            claim_node,
            node_type="Claim",
            claim_id=claim_id
        )

        policy_node = "POLICY_" + str(row["policy_id"])

        customer_node = "CUSTOMER_" + str(row["customer_id"])

        if policy_node in graph:

            graph.add_edge(
                policy_node,
                claim_node,
                relationship="HAS_CLAIM"
            )

        if customer_node in graph:

            graph.add_edge(
                customer_node,
                claim_node,
                relationship="RAISED_CLAIM"
            )

    return graph


# ==========================================
# 8. LANGGRAPH CLAIM STATE
# ==========================================

class InsuranceClaimState(TypedDict):

    claim_id: str
    customer_id: str
    policy_id: str
    evidence: str
    graph_evidence: str
    summary: str
    review_status: str
    review_reasons: str


# ==========================================
# 9. RECEIVE CLAIM
# ==========================================

def receive_claim(state: InsuranceClaimState):

    claim_id = state["claim_id"]

    claim_row = claims[
        claims["claim_id"] == claim_id
    ].iloc[0]

    return {
        "customer_id": str(claim_row["customer_id"]),
        "policy_id": str(claim_row["policy_id"])
    }


# ==========================================
# 10. RETRIEVE POLICY DOCUMENT EVIDENCE
# ==========================================

def retrieve_policy_evidence(state: InsuranceClaimState):

    claim_id = state["claim_id"]

    claim_row = claims[
        claims["claim_id"] == claim_id
    ].iloc[0]

    claim_question = (
        f"Review the insurance claim {claim_id}. "
        f"Claim type: {claim_row['claim_type']}. "
        f"Reported condition: {claim_row['reported_condition']}. "
        f"Event date: {claim_row['event_date']}. "
        "Find relevant policy conditions, rider coverage, "
        "waiting periods, survival periods and exclusions."
    )

    query_embedding = model.encode([claim_question])

    retrieval_results = collection.query(
        query_embeddings=query_embedding.astype("float32").tolist(),
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )

    documents = retrieval_results["documents"][0]

    metadatas = retrieval_results["metadatas"][0]

    evidence_parts = []

    for document, metadata in zip(documents, metadatas):

        source = metadata.get(
            "document_name",
            "Source not available"
        )

        section = metadata.get(
            "section_heading",
            "Section not available"
        )

        evidence_parts.append(
            f"Source: {source}\n"
            f"Section: {section}\n"
            f"Evidence: {document}"
        )

    evidence = "\n\n".join(evidence_parts)

    return {"evidence": evidence}


# ==========================================
# 11. RETRIEVE KNOWLEDGE GRAPH EVIDENCE
# ==========================================

def retrieve_graph_evidence(state: InsuranceClaimState):

    claim_id = state["claim_id"]

    customer_id = state["customer_id"]

    policy_id = state["policy_id"]

    claim_node = "CLAIM_" + claim_id

    customer_node = "CUSTOMER_" + customer_id

    policy_node = "POLICY_" + policy_id

    evidence_parts = []

    # Customer information
    if customer_node in insurance_graph:

        customer_data = insurance_graph.nodes[customer_node]

        evidence_parts.append(
            f"Customer ID: {customer_id}\n"
            f"Customer Name: {customer_data.get('name')}"
        )

    # Policy information
    if policy_node in insurance_graph:

        policy_data = insurance_graph.nodes[policy_node]

        evidence_parts.append(
            f"Policy ID: {policy_id}\n"
            f"Policy Status: {policy_data.get('policy_status')}"
        )

        # Find connected riders
        for rider_node in insurance_graph.successors(policy_node):

            rider_data = insurance_graph.nodes[rider_node]

            if rider_data.get("node_type") == "Rider":

                evidence_parts.append(
                    f"Rider ID: {rider_data.get('rider_id')}\n"
                    f"Rider Status: {rider_data.get('rider_status')}"
                )

    # Claim information
    if claim_node in insurance_graph:

        evidence_parts.append(
            f"Claim ID: {claim_id}\n"
            "Claim is connected to the customer and policy "
            "in the Knowledge Graph."
        )

    graph_evidence = "\n\n".join(evidence_parts)

    return {"graph_evidence": graph_evidence}


# ==========================================
# 12. HUMAN REVIEW FLAG
# ==========================================

def human_review_flag(state: InsuranceClaimState):

    review_reasons = []

    # Check diagnosis date
    if "diagnosis_date" not in claims.columns:

        review_reasons.append(
            "Diagnosis date is not available in the claim dataset."
        )

    # Check historical rider information
    historical_fields = [
        "lapse_effective_date",
        "reinstatement_date",
        "historical_rider_status"
    ]

    for field in historical_fields:

        if field not in riders.columns:

            review_reasons.append(
                f"Historical rider field missing: {field}"
            )

    return {
        "review_status": "HUMAN_REVIEW_REQUIRED",
        "review_reasons": "\n".join(review_reasons)
    }


# ==========================================
# 13. GENERATE GEMINI CLAIM SUMMARY
# ==========================================


def generate_claim_summary(state: InsuranceClaimState):

    client = connect_gemini()

    claim_row = claims[
        claims["claim_id"] == state["claim_id"]
    ].iloc[0]

    prompt = f"""
You are an insurance claims decision-support assistant.

Review the following synthetic insurance claim.

CLAIM DETAILS:

Claim ID: {state["claim_id"]}
Customer ID: {state["customer_id"]}
Policy ID: {state["policy_id"]}

Claim Type: {claim_row["claim_type"]}
Reported Condition: {claim_row["reported_condition"]}
Event Date: {claim_row["event_date"]}
Notification Date: {claim_row["notification_date"]}

Documents Received:
{claim_row["documents_received_summary"]}

Initial Workflow Status:
{claim_row["initial_workflow_status"]}

POLICY DOCUMENT EVIDENCE:
{state["evidence"]}

KNOWLEDGE GRAPH EVIDENCE:
{state["graph_evidence"]}

HUMAN REVIEW STATUS:
{state["review_status"]}

REVIEW REASONS:
{state["review_reasons"]}

INSTRUCTIONS:

1. Clearly mention the actual reported medical condition.
2. Identify which documents have been received and which are pending.
3. Explain relevant policy and rider conditions.
4. Mention the waiting period and survival period where relevant.
5. Explain why missing information requires human review.
6. Do not invent medical details, dates or policy status.
7. Do not assume that a condition name alone establishes eligibility.
8. Do not treat current rider status as proof of historical coverage.
9. Use only the supplied claim and policy evidence.
10. Do not automatically approve or reject the claim.
11. State that an authorised human reviewer has final authority.

Prepare a structured and professional claim-review summary.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty claim summary."
        )

    return {"summary": response.text}



# ==========================================
# 14. BUILD LANGGRAPH WORKFLOW
# ==========================================

def build_claim_workflow():

    workflow = StateGraph(InsuranceClaimState)

    workflow.add_node(
        "receive_claim",
        receive_claim
    )

    workflow.add_node(
        "retrieve_policy_evidence",
        retrieve_policy_evidence
    )

    workflow.add_node(
        "retrieve_graph_evidence",
        retrieve_graph_evidence
    )

    workflow.add_node(
        "human_review_flag",
        human_review_flag
    )

    workflow.add_node(
        "generate_claim_summary",
        generate_claim_summary
    )

    workflow.add_edge(
        START,
        "receive_claim"
    )

    workflow.add_edge(
        "receive_claim",
        "retrieve_policy_evidence"
    )

    workflow.add_edge(
        "retrieve_policy_evidence",
        "retrieve_graph_evidence"
    )

    workflow.add_edge(
        "retrieve_graph_evidence",
        "human_review_flag"
    )

    workflow.add_edge(
        "human_review_flag",
        "generate_claim_summary"
    )

    workflow.add_edge(
        "generate_claim_summary",
        END
    )

    return workflow.compile()


# ==========================================
# 15. INITIALIZE PROJECT COMPONENTS
# ==========================================

try:

    customers, policies, riders, claims = load_datasets()

    model = load_embedding_model()

    chroma_client, collection = connect_chromadb(model)

    insurance_graph = build_knowledge_graph(
        customers,
        policies,
        riders,
        claims
    )

    st.success(
        "Insurance datasets loaded successfully!"
    )

    st.success(
        f"ChromaDB connected: {collection.count()} document chunks"
    )

    st.success(
        f"Knowledge Graph ready: "
        f"{insurance_graph.number_of_nodes()} nodes "
        f"and {insurance_graph.number_of_edges()} relationships"
    )

    st.success(
        "Embedding model loaded successfully!"
    )

except Exception as e:

    st.error("Project initialization failed.")

    st.exception(e)

    st.stop()


# ==========================================
# 16. PROJECT OVERVIEW
# ==========================================

st.divider()

st.header("Project Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Customers",
        len(customers)
    )

with col2:

    st.metric(
        "Policies",
        len(policies)
    )

with col3:

    st.metric(
        "Claims",
        len(claims)
    )

with col4:

    st.metric(
        "Knowledge Graph Nodes",
        insurance_graph.number_of_nodes()
    )


# ==========================================
# 17. KNOWLEDGE GRAPH VISUALIZATION
# ==========================================

st.divider()

st.header("🕸️ Interactive Insurance Knowledge Graph")

st.write(
    "Select a claim to explore its connected customer, "
    "policy and rider relationships."
)

graph_claim_id = st.selectbox(
    "Select Claim for Graph Visualization",
    claims["claim_id"].astype(str).tolist(),
    key="graph_claim_selector"
)

claim_node = "CLAIM_" + graph_claim_id

undirected_graph = insurance_graph.to_undirected()

if claim_node in undirected_graph:

    selected_subgraph = nx.ego_graph(
        undirected_graph,
        claim_node,
        radius=2
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    pos = nx.spring_layout(
        selected_subgraph,
        seed=42,
        k=0.9
    )

    node_colors = []

    for node in selected_subgraph.nodes:

        node_type = selected_subgraph.nodes[node].get(
            "node_type"
        )

        if node_type == "Customer":
            node_colors.append("skyblue")

        elif node_type == "Policy":
            node_colors.append("lightgreen")

        elif node_type == "Rider":
            node_colors.append("orange")

        elif node_type == "Claim":
            node_colors.append("lightcoral")

        else:
            node_colors.append("lightgray")

    nx.draw_networkx(
        selected_subgraph,
        pos,
        ax=ax,
        with_labels=True,
        node_color=node_colors,
        node_size=2200,
        font_size=8,
        font_weight="bold",
        arrows=True
    )

    ax.set_title(
        f"Relationships for {graph_claim_id}"
    )

    ax.axis("off")

    st.pyplot(fig)

    plt.close(fig)

else:

    st.warning(
        "No Knowledge Graph information found for this claim."
    )


# ==========================================
# 17. INSURANCE CLAIM REVIEW INTERFACE
# ==========================================

st.divider()

st.header("🔍 Insurance Claim Review")

st.write(
    "Select a synthetic insurance claim to retrieve "
    "policy evidence, explore Knowledge Graph relationships "
    "and generate an AI-assisted review summary."
)

claim_options = claims["claim_id"].astype(str).tolist()

selected_claim = st.selectbox(
    "Select Claim ID",
    claim_options
)

if st.button(
    "Process Insurance Claim",
    type="primary"
):

    with st.spinner(
        "Processing claim. Please wait..."
    ):

        try:

            claim_workflow = build_claim_workflow()

            initial_state = {
                "claim_id": selected_claim,
                "customer_id": "",
                "policy_id": "",
                "evidence": "",
                "graph_evidence": "",
                "summary": "",
                "review_status": "",
                "review_reasons": ""
            }

            result = claim_workflow.invoke(initial_state)

            st.success(
                "Claim processing completed!"
            )

            # Claim details
            st.subheader("Claim Details")

            st.write(
                "Claim ID:",
                result["claim_id"]
            )

            st.write(
                "Customer ID:",
                result["customer_id"]
            )

            st.write(
                "Policy ID:",
                result["policy_id"]
            )

            # Human review status
            st.subheader("Human Review Status")

            st.warning(
                result["review_status"]
            )

            st.write(
                result["review_reasons"]
            )

            # Policy evidence
            st.subheader(
                "Policy Document Evidence"
            )

            st.text(result["evidence"])

            # Graph evidence
            st.subheader(
                "Knowledge Graph Evidence"
            )

            st.text(result["graph_evidence"])

            # Gemini summary
            st.subheader(
                "Gemini AI Claim Summary"
            )

            st.markdown(
                result["summary"]
            )

            st.info(
                "This application provides decision support only. "
                "An authorised human reviewer retains final "
                "decision-making authority."
            )

        except Exception as e:

            st.error(
                "Claim processing failed."
            )

            st.exception(e)








