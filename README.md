**RAG-pipeline-end-to-end** is a complete Retrieval-Augmented Generation (RAG) pipeline built with Streamlit and NVIDIA NIM APIs. It demonstrates the full flow of:

1. **Vector Embeddings** — Converts text queries and documents into numerical vectors using NVIDIA's embedding models
2. **Semantic Search** — Uses cosine similarity to find the most relevant documents from a corpus
3. **Hallucination Prevention** — Implements a configurable similarity threshold (0.40) that refuses to answer if confidence is too low
4. **Contextual LLM Generation** — Generates grounded answers using NVIDIA's LLM models (Llama, Mixtral) with retrieved context
5. **Full Transparency** — Includes a metrics expander showing all vector similarities and the math behind the answers

---

## How to Run

### Prerequisites
- Python 3.8+
- NVIDIA NIM API key (free from [build.nvidia.com](https://build.nvidia.com))

### Installation & Execution

```bash
# Install dependencies
pip install streamlit numpy openai

# Run the application
streamlit run samplepipeline.py
```

### Usage
1. Enter your NVIDIA NIM API key in the sidebar
2. Select your preferred embedding and chat models
3. Type a question (e.g., "How long can I work abroad?")
4. The pipeline:
   - Embeds your query
   - Searches the document corpus for similar passages
   - Checks if similarity exceeds the threshold
   - Generates a grounded answer or rejects with low confidence
5. Expand "View Technical Vector Search Metrics" to see all similarity scores and the exact math

---

## Gist of This Project

This is an **educational RAG reference implementation** that makes the "black box" transparent. Instead of hiding vector operations behind abstractions, it explicitly shows:
- How embeddings work (vector representations)
- How semantic search works (cosine similarity matrix)
- How RAG prevents hallucinations (threshold-based guardrails)
- Exact similarity scores for every document in the corpus

Perfect for learning or building production RAG systems with accountability and explainability.
