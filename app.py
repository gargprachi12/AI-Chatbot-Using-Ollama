import streamlit as st
from ollama import chat, embed
from pypdf import PdfReader
import numpy as np

# Page configuration
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #17365D;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #555;
}
</style>
""", unsafe_allow_html=True)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "pdf_embeddings" not in st.session_state:
    st.session_state.pdf_embeddings = []

# Sidebar

with st.sidebar:
    st.title("🤖 AI Assistant")
    st.write("Powered by Llama 3.2")
    st.divider()

    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:
        pdf_reader = PdfReader(uploaded_file)

        text = ""

        for page in pdf_reader.pages:
            text += page.extract_text() or ""

        st.session_state.pdf_text = text

        st.success("PDF uploaded successfully!")

    st.write("Your personal AI chatbot.")

    # Response Style Selector
    response_style = st.selectbox(
        "Choose Response Style",
        ["Simple", "Professional", "Detailed"]
    )

    # Search Chat History
    search_query = st.text_input(
        "🔍 Search Chat History",
        placeholder="Search your messages..."
    )

    st.divider()

    # Clear Chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Download Chat History
    chat_text = ""

    for message in st.session_state.messages:
        chat_text += f"{message['role']}: {message['content']}\n\n"

    st.download_button(
        label="📥 Download Chat History",
        data=chat_text,
        file_name="chat_history.txt",
        mime="text/plain",
        use_container_width=True
    )


# Text Chunking Function
def split_text(text, chunk_size=500):
    
    chunks = []

    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

    return chunks

# Calculate Cosine Similarity

def cosine_similarity(vector1, vector2):

    dot_product = np.dot(vector1, vector2)

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    similarity = dot_product / (norm1 * norm2)

    return similarity

if st.button("Test Cosine Similarity"):
    vector_a = np.array([1, 2, 3])
    vector_b = np.array([1, 2, 3])

    score = cosine_similarity(vector_a, vector_b)

    st.write("Similarity Score:", score)

# Create chunks from PDF text
pdf_chunks = []

if st.session_state.pdf_text:
    pdf_chunks = split_text(st.session_state.pdf_text)

    st.write("Total PDF Chunks:", len(pdf_chunks))

    with st.expander("View PDF Chunks"):
        for i, chunk in enumerate(pdf_chunks):
            st.write(f"Chunk {i + 1}")
            st.write(chunk)
            st.divider()



# Main heading
st.title("My AI Chatbot")


# Display extracted PDF text
if st.session_state.pdf_text:
    with st.expander("📄 View Extracted PDF Text"):
        st.text(st.session_state.pdf_text[:3000])
st.markdown(
    '<p class="subtitle">Ask me anything. I am here to help!</p>',
    unsafe_allow_html=True
)

# Display messages

if search_query:
    for message in st.session_state.messages:
        if search_query.lower() in message["content"].lower():
            st.write(f"**{message['role'].capitalize()}:**")
            st.markdown(message["content"])

else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Type your message here..."):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:

                if response_style == "Simple":
                    system_prompt = """
                    You are a helpful AI assistant.
                    Explain everything in very simple language.
                    Use short sentences and easy examples.
                    """

                elif response_style == "Professional":
                    system_prompt = """
                    You are a professional AI assistant.
                    Give clear, formal, and well-structured answers.
                    Use appropriate technical terms.
                    """

                else:
                    system_prompt = """
                    You are a detailed AI assistant.
                    Explain concepts thoroughly, step by step.
                    Include examples and important points.
                    """

                # RAG: Retrieve Relevant PDF Chunks

                if st.session_state.pdf_text and st.session_state.pdf_embeddings:

                    question_result = embed(
                        model="nomic-embed-text",
                        input=prompt
                    )

                    question_embedding = question_result["embeddings"][0]

                    scores = []

                    for i, chunk_embedding in enumerate(st.session_state.pdf_embeddings):
                        score = cosine_similarity(
                            question_embedding,
                            chunk_embedding
                        )

                        scores.append((score, i))

                    scores.sort(reverse=True)

                    top_chunks = []

                    for score, index in scores[:3]:
                        top_chunks.append(pdf_chunks[index])

                    retrieved_context = "\n\n".join(top_chunks)

                    system_prompt += f"""

                    Answer the user's question using the following retrieved PDF content.
                    If the answer is not available in this content, say so clearly.

                    PDF Context:
                    {retrieved_context}
                    """

                messages = [
                    {"role": "system", "content": system_prompt}
                ] + st.session_state.messages

                response = chat(
                    model="llama3.2",
                    messages=messages,
                    stream=True
                )

                answer = st.write_stream(
                    chunk.message.content
                    for chunk in response
                )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {e}")


# Generate Embeddings for PDF Chunks

if st.button("Generate PDF Embeddings"):

    if pdf_chunks:

        result = embed(
            model="nomic-embed-text",
            input=pdf_chunks
        )

        st.session_state.pdf_embeddings = result["embeddings"]

        st.success("PDF Embeddings Generated Successfully!")

        st.write("Total Embeddings:", len(result["embeddings"]))

        st.write("Vector Dimensions:", len(result["embeddings"][0]))

    else:
        st.warning("Please upload a PDF first.")

# Search PDF using Vector Similarity

question = st.text_input("Ask a question about your PDF")

if question and st.session_state.pdf_embeddings:

    question_result = embed(
        model="nomic-embed-text",
        input=question
    )

    question_embedding = question_result["embeddings"][0]

    scores = []

    for i, chunk_embedding in enumerate(st.session_state.pdf_embeddings):

        score = cosine_similarity(
            question_embedding,
            chunk_embedding
        )

        scores.append((score, i))

    scores.sort(reverse=True)

    st.write("Similarity Scores:", scores)

    # Retrieve Top 3 Relevant Chunks
    top_chunks = []

    for score, index in scores[:3]:
        top_chunks.append(pdf_chunks[index])

    st.write("Most Relevant PDF Chunks:")

    for i, chunk in enumerate(top_chunks):
        st.write(f"Chunk {i + 1}")
        st.write(chunk)

    # Combine Retrieved Chunks
    retrieved_context = "\n\n".join(top_chunks)

    st.write("Retrieved Context:")
    st.write(retrieved_context)

    st.success("Question Embedding Generated Successfully!")