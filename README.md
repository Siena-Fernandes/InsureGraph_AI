# InsureGraph AI
### AI-Powered Life Insurance Claim Review and Decision Support System

**Live Demo:** https://insuregraph-ai-siena.streamlit.app/

## 1. Project Overview

InsureGraph AI is an AI-powered life insurance claim review application that combines Retrieval-Augmented Generation (RAG), Knowledge Graphs, and LangGraph to support evidence-based claim assessment.

The application retrieves relevant information from insurance policy documents, connects customer, policy, rider, and claim relationships, and generates structured claim review summaries.

It is designed to help reviewers identify missing information, understand policy conditions, and make more informed decisions.

**Important:** The application provides decision support only. Final claim approval or rejection must be made by an authorised human reviewer.

## 2. Key Features

- **RAG-based document retrieval:** Retrieves relevant information from insurance policy documents and claim procedures.
- **Knowledge Graph:** Represents relationships between customers, policies, riders, and claims.
- **Graph-based evidence:** Uses connected insurance entities to provide additional context during claim review.
- **LangGraph workflow:** Organises the claim review process into structured steps.
- **AI-generated summaries:** Uses Google Gemini to generate understandable claim review summaries.
- **Human-in-the-loop review:** Flags incomplete information for human assessment instead of making unsupported decisions.
- **Interactive dashboard:** Provides project information, knowledge graph visualisation, and claim review functionality.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangGraph | Workflow orchestration |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Google Gemini API | AI-generated summaries |
| NetworkX | Knowledge Graph creation |
| Matplotlib | Graph visualisation |
| PyMuPDF | PDF text extraction |
| Pandas | Data handling |

## 4. System Architecture

The application follows this workflow:

1. **Document ingestion:** Reads fictional life insurance policy documents and claim procedures.
2. **Text processing:** Extracts and divides documents into smaller text chunks.
3. **Embedding generation:** Converts text chunks into numerical representations using Sentence Transformers.
4. **Vector storage:** Stores embeddings in ChromaDB for similarity-based retrieval.
5. **Evidence retrieval:** Retrieves relevant policy information for a selected claim.
6. **Knowledge Graph:** Connects customers, policies, riders, and claims to provide relationship-based context.
7. **Workflow orchestration:** Uses LangGraph to organise the claim review process.
8. **AI summarisation:** Uses Google Gemini to generate an evidence-based review summary.
9. **Human review:** Presents findings and missing information for authorised human assessment.

## 5. Insurance Business Rules

The project demonstrates several important life insurance claim review conditions:

- Critical illness coverage depends on the applicable rider and its status.
- The rider must satisfy the relevant selection, issuance, and active-status requirements.
- Policy lapse and reinstatement information must be checked against the relevant event date.
- A 30-calendar-day survival period is considered for the applicable critical illness rider.
- Missing diagnosis dates or historical rider information may require human review.
- Potential pre-existing condition concerns are referred for human assessment rather than automatic rejection.

## 6. Project Data

The project uses fictional insurance policy documents and synthetic datasets.

The datasets include:

- Customers
- Policies
- Riders
- Claims
- RAG evaluation questions
- Data dictionary

No real customer or insurance claim information is used.

## 7. Application Modules

The deployed application includes:

- Project Overview
- Interactive Insurance Knowledge Graph
- Claim Review

Users can explore insurance relationships and select a claim to generate a structured review summary.

## 8. How to Run Locally

**Prerequisites:** Python 3.11 and pip.

1. Clone the repository:

   `git clone https://github.com/Siena-Fernandes/InsureGraph_AI.git`

2. Open the project folder:

   `cd InsureGraph_AI`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Configure your Gemini API key using Streamlit secrets. Create `.streamlit/secrets.toml` and add:

   `GEMINI_API_KEY = "your-api-key"`

   Keep this file private. Do not upload API keys or secrets to GitHub.

5. Start the application:

   `streamlit run app.py`

## 9. Testing and Limitations

The deployed application was manually tested using two synthetic claims: CLM-4001 and CLM-4002.

Both tests successfully demonstrated evidence retrieval, Knowledge Graph relationships, AI-generated summaries, and human-review flagging.

The remaining synthetic claims have not been manually tested on the deployed application.

This is an educational portfolio project using fictional documents and synthetic data. It is not a production insurance claims system and has not been validated for real-world claim adjudication.

## 10. Future Enhancements

- Expand claim testing and RAG evaluation.
- Improve retrieval accuracy and evidence traceability.
- Add more insurance claim scenarios.
- Enhance explainability and review reporting.
- Explore additional GraphRAG capabilities.

## 11. Live Application

Explore the deployed application:

https://insuregraph-ai-siena.streamlit.app/

## 12. Repository

GitHub: https://github.com/Siena-Fernandes/InsureGraph_AI

---

**Developed as an AI and Data Science portfolio project focused on life insurance claim review and decision support.**

