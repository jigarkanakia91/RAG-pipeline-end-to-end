import streamlit as st
import numpy as np
from openai import OpenAI

# =========================================================
# 1. SETUP & CONFIGURATION
# =========================================================
st.set_page_config(page_title="AI Semantic Search Engine (NVIDIA NIM)", layout="wide")
st.title("Advanced Single-File Semantic Search & RAG — NVIDIA NIM Edition")
st.caption("Proves: Vector Embeddings, Cosine Similarity Matrix, and Contextual RAG Generation using NVIDIA NIM.")

# Secure API Key Entry (NVIDIA NIM keys look like: nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxx)
api_key = st.sidebar.text_input("Enter NVIDIA NIM API Key (nvapi-...)", type="password")

# Model selectors (NVIDIA NIM catalog model IDs)
embed_model = st.sidebar.selectbox(
    "Embedding Model",
    ["nvidia/nv-embedqa-e5-v5", "nvidia/nv-embed-v1", "nvidia/llama-3.2-nv-embedqa-1b-v2"],
    index=0
)
chat_model = st.sidebar.selectbox(
    "Chat / LLM Model",
    ["meta/llama-3.1-405b-instruct", "meta/llama-3.3-70b-instruct", "mistralai/mixtral-8x22b-instruct-v0.1"],
    index=0
)

if not api_key:
    st.info("Please enter your NVIDIA NIM API Key in the sidebar to begin. Get one free at build.nvidia.com")
    st.stop()

# Initialize OpenAI-compatible client pointed at NVIDIA's hosted NIM endpoint
client = OpenAI(
    api_key=api_key,
    base_url="https://integrate.api.nvidia.com/v1"
)

# Local document store acting as an in-memory vector database
DOCUMENT_CORPUS = [
    "Our company remote work policy allows working from any country for up to 90 days per calendar year.",
    "The standard health insurance package covers 100% of preventative care and annual physical examinations.",
    "Expense reports must be submitted by the last Friday of every month to guarantee next-cycle reimbursement.",
    "Performance reviews are held biannually in June and December, dictating annual merit salary increases.",
    "Engineering teams utilize bi-weekly sprint cycles with mandatory retrospective meetings on Fridays."
]

# =========================================================
# 2. HELPER MATHEMATICAL FUNCTIONS
# =========================================================
def get_embedding(text: str, input_type: str = "passage") -> list:
    """
    Generates text embeddings using an NVIDIA NIM embedding model.
    input_type must be 'query' when embedding the user's question,
    and 'passage' when embedding documents in the corpus.
    """
    response = client.embeddings.create(
        model=embed_model,
        input=[text],
        encoding_format="float",
        extra_body={
            "input_type": input_type,
            "truncate": "NONE"
        }
    )
    return response.data[0].embedding

def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """Calculates the cosine similarity score between two vector arrays."""
    a, b = np.array(vec_a), np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# =========================================================
# 3. CORE APPLICATION LOGIC
# =========================================================
user_query = st.text_input("Ask a question about company policy:", placeholder="e.g., How long can I work abroad?")

if user_query:
    with st.spinner("Processing vectors and generating structured answer via NVIDIA NIM..."):
        try:
            # Step A: Vectorize the user query (input_type='query')
            query_vector = get_embedding(user_query, input_type="query")

            # Step B: Perform Vector Search across document corpus (input_type='passage')
            scored_docs = []
            for doc in DOCUMENT_CORPUS:
                doc_vector = get_embedding(doc, input_type="passage")
                similarity = cosine_similarity(query_vector, doc_vector)
                scored_docs.append((similarity, doc))

            # Sort documents by highest similarity score
            scored_docs.sort(key=lambda x: x[0], reverse=True)
            top_score, top_match = scored_docs[0]

            # Step C: Self-Correcting Threshold Logic
            THRESHOLD = 0.40
            if top_score < THRESHOLD:
                st.warning(f"Context Guardrail Alert: Low similarity score ({top_score:.2f}). Refusing to answer to prevent hallucination.")
                context_to_use = "No relevant context found."
                system_instruction = "The user asked a question but no relevant context was found. Politely explain that you do not have access to this information."
            else:
                context_to_use = top_match
                system_instruction = "You are a precise corporate assistant. Answer the user's question using ONLY the provided Context. If the context does not answer the question, say so."

            # Step D: Contextual Generation via RAG using NVIDIA NIM chat model
            prompt = f"Context: {context_to_use}\n\nQuestion: {user_query}"

            response = client.chat.completions.create(
                model=chat_model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,   # Low temperature guarantees determinism
                top_p=1.0,
                max_tokens=512
            )

            answer_text = response.choices[0].message.content

            # =========================================================
            # 4. USER INTERFACE DISPLAY
            # =========================================================
            st.subheader("AI Response")
            st.write(answer_text)

            # Technical Verification Metrics Expander
            with st.expander("View Technical Vector Search Metrics (Proof of Knowledge)"):
                st.write(f"**Top Extracted Vector Context:** \"{top_match}\"")
                st.metric(label="Cosine Similarity Score", value=f"{top_score:.4f}", delta=f"Threshold: {THRESHOLD}")

                st.write("**All Corpus Match Rankings:**")
                for score, doc in scored_docs:
                    st.write(f"- `[{score:.4f}]` {doc}")

                st.write("---")
                st.write(f"**Embedding Model:** `{embed_model}`")
                st.write(f"**Chat Model:** `{chat_model}`")

        except Exception as e:
            st.error(f"An error occurred: {e}")
