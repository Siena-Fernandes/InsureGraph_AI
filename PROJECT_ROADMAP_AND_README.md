# InsureGraph AI – Project Roadmap and Starter Pack

## Project purpose
Build a portfolio-grade, fictional life-insurance claims intelligence and decision-support application using RAG, GraphRAG and a controlled multi-agent workflow. It retrieves policy evidence, connects related entities and produces evidence-linked investigation summaries. It does not approve or reject real claims.

## Important scope and safety
- All documents and records in this pack are synthetic and created for learning.
- They are not real insurance contracts, medical rules, regulatory guidance or legal advice.
- Use synthetic data only. Never upload real customer or medical information.
- The system must return "insufficient information" or "human review required" when evidence is missing, dates conflict or documents disagree.
- A human reviewer retains all final decision authority.

## Initial use case
Investigate a fictional critical-illness rider claim by checking policy and rider status, waiting-period timing, survival-period timing, listed condition definitions, potential pre-existing-condition indicators, required evidence and relevant source clauses.

## Folder structure
- documents/: four fictional PDF knowledge sources
- datasets/: synthetic CSV data and a small gold-question set
- roadmap/: this detailed roadmap

## Roadmap (one phase at a time)

### Phase 0 – Scope and project setup
Deliverables: confirmed use case, project folder, virtual environment, Git repository, requirements file, README.
Learn: project structure, terminal basics, virtual environments, Git basics.
Exit check: Python runs from the project's virtual environment and a simple script executes.

### Phase 1 – Python and data orientation
Deliverables: inspect the CSV files with pandas; data dictionary; basic data-quality report.
Learn: rows/columns, data types, missing values, IDs, joins, date parsing.
Exit check: explain how customer_id, policy_id, rider_id and claim_id connect.

### Phase 2 – Document ingestion
Deliverables: PDF loader; extracted text; metadata records containing document_id, title, version, section and page.
Learn: PDF parsing, metadata, document provenance.
Exit check: retrieve a clause and identify its source document and section.

### Phase 3 – Chunking and embeddings
Deliverables: chunking pipeline; embedding generation; experiment notes on chunk size and overlap.
Learn: tokens, chunks, embeddings, semantic similarity.
Exit check: explain why chunking and embeddings are needed.

### Phase 4 – Baseline RAG
Deliverables: local vector store, retriever, prompt template, grounded answer with citations, "I don't know" behaviour.
Learn: vector search, top-k retrieval, prompt grounding, citation mapping.
Exit check: answer the gold questions and abstain when evidence is absent.

### Phase 5 – RAG evaluation
Deliverables: repeatable evaluation script and result table for retrieval and answer quality.
Learn: context precision, context recall, faithfulness, answer relevance, error analysis.
Exit check: identify at least three failure modes and improve one.

### Phase 6 – Knowledge graph design
Deliverables: graph schema, entity/relation extraction plan, synthetic graph records.
Initial nodes: Customer, Policy, Rider, Claim, Condition, Exclusion, WaitingPeriod, Document, Clause, Evidence.
Initial relationships: OWNS, HAS_RIDER, HAS_CLAIM, COVERS, HAS_WAITING_PERIOD, HAS_EXCLUSION, SUPPORTED_BY, REQUIRES_EVIDENCE, APPLIES_TO.
Learn: nodes, edges, properties, graph traversal, entity resolution.
Exit check: draw and explain one claim's relationship path.

### Phase 7 – GraphRAG
Deliverables: graph database, graph retriever, vector + graph retrieval fusion, evidence-linked answer.
Learn: graph traversal, hybrid retrieval, when graph context adds value.
Exit check: compare baseline RAG and GraphRAG on multi-hop questions.

### Phase 8 – Agentic workflow
Deliverables: LangGraph state schema and a controlled workflow with Supervisor, Policy Research, Claims Review, Evidence Check and Report agents.
Learn: state, nodes, edges, conditional routing, tool calling, retries, handoffs.
Exit check: trace one request through the workflow and explain why each agent ran.

### Phase 9 – Guardrails and human review
Deliverables: policy-status/date validation, missing-evidence checks, conflict detection, PII-safe synthetic-data policy, human-review routing and audit log.
Learn: deterministic checks vs LLM reasoning, tool permissions, safe abstention.
Exit check: risky or ambiguous test cases route to human review.

### Phase 10 – Application and observability
Deliverables: Streamlit UI, query history, source citations, graph evidence view, LangSmith tracing if budget allows.
Learn: application flow, logging, debugging, observability.
Exit check: demonstrate an end-to-end case from question to evidence report.

### Phase 11 – Testing, packaging and portfolio
Deliverables: unit tests, integration tests, evaluation report, architecture diagram, GitHub README, demo script, resume bullets and interview Q&A.
Exit check: another person can set up and run the project using your README.

## Proposed architecture
User question -> input validation -> Supervisor workflow -> parallel/conditional specialist tasks:
1. Policy retrieval: vector search over policy/rider/SOP documents.
2. Graph investigation: traverse Policy-Rider-Claim-Condition-Clause relationships.
3. Claim data check: deterministic checks on synthetic CSV/database records.
4. Evidence verifier: confirm every factual statement has source support; identify conflicts/missing data.
5. Report generator: concise findings, source citations, uncertainty and human-review status.

The first version should be a reliable RAG system before adding graph retrieval and agents. This makes improvements measurable and easier to debug.

## Suggested low-cost technology choices
- Python and VS Code
- pandas for tabular data
- a PDF text extraction library
- sentence-transformers or another low-cost embedding option
- ChromaDB or FAISS for vector search
- Neo4j Aura Free/local Neo4j, subject to current plan availability, for graph experiments
- LangChain for loaders/retrievers and LangGraph for orchestration
- Streamlit for a simple demo UI
- RAGAS or a small custom evaluation harness
- Optional hosted LLM API with a strict spending cap; prefer a free/local model where practical

We will verify current pricing and compatibility at the time each tool is introduced. Do not subscribe to paid services before we discuss them.

## Starter dataset notes
- customers.csv: synthetic customer records
- policies.csv: policy and rider status snapshot
- riders.csv: rider commencement, waiting-period end and synthetic disclosure notes
- claims.csv: fictional claim events and workflow status
- rag_evaluation_questions.csv: initial expected-answer test set

Dates and statuses are deliberately varied to create test scenarios. The CSVs are teaching data, not statistically representative and not suitable for model training or actuarial inference.

## Suggested weekly rhythm (2–3 hours/day)
- Session 1: concept and setup
- Session 2: guided implementation
- Session 3: run and inspect outputs
- Session 4: debugging and explain-back
- Session 5: test cases and short interview explanation
Move to the next phase only after the exit check is passed.
