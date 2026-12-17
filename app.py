
import streamlit as st
from ollama import chat, embed
from pypdf import PdfReader
import numpy as np
import sqlite3
from io import BytesIO

# Page Configuration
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

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


# SQLite Database Connection
def get_db_connection():

    conn = sqlite3.connect("chatbot_memory.db")
    return conn


# Create Memories Table
def create_memory_table():

    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


create_memory_table()


# Save Memory to SQLite
def save_memory_to_db(memory):

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO memories (memory)
        SELECT ?
        WHERE NOT EXISTS (
            SELECT 1 FROM memories WHERE memory = ?
        )
        """,
        (memory, memory)
    )

    conn.commit()
    conn.close()


# Save Long-Term Memory
def save_memory(memory):

    memory = memory.strip()

    if memory:
        save_memory_to_db(memory)


# Get All Memories
def get_all_memories():

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT memory FROM memories")

    memories = cursor.fetchall()

    conn.close()

    return [memory[0] for memory in memories]


# Search Long-Term Memory
def search_memory(question):

    stored_memories = get_all_memories()

    if not stored_memories:
        return []

    result = embed(
        model="nomic-embed-text",
        input=question
    )

    question_embedding = result["embeddings"][0]

    scores = []

    for memory in stored_memories:

        memory_result = embed(
            model="nomic-embed-text",
            input=memory
        )

        memory_embedding = memory_result["embeddings"][0]

        score = cosine_similarity(
            question_embedding,
            memory_embedding
        )

        scores.append((score, memory))

    scores.sort(reverse=True, key=lambda x: x[0])

    relevant_memories = [
        memory for score, memory in scores[:3]
    ]

    return relevant_memories


# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []

if "pdf_embeddings" not in st.session_state:
    st.session_state.pdf_embeddings = []

if "pdf_file_data" not in st.session_state:
    st.session_state.pdf_file_data = None


# Sidebar
with st.sidebar:

    st.title("🤖 AI Assistant")
    st.write("Powered by Llama 3.2")

    st.divider()

    # PDF Assistant
    st.subheader("📄 PDF Assistant")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    # Process newly uploaded PDF
    if uploaded_file is not None:

        file_data = uploaded_file.getvalue()

        if file_data != st.session_state.pdf_file_data:

            try:
                pdf_reader = PdfReader(BytesIO(file_data))

                extracted_text = ""

                for page in pdf_reader.pages:
                    extracted_text += page.extract_text() or ""

                st.session_state.pdf_file_data = file_data
                st.session_state.pdf_text = extracted_text
                st.session_state.pdf_chunks = split_text(extracted_text)
                st.session_state.pdf_embeddings = []

                if extracted_text.strip():
                    st.success("PDF uploaded successfully!")
                else:
                    st.warning("No readable text found in this PDF.")

            except Exception as e:
                st.error(f"PDF Error: {e}")

    # Generate PDF Embeddings
    if st.button(
        "Generate PDF Embeddings",
        use_container_width=True
    ):

        if st.session_state.pdf_chunks:

            try:
                result = embed(
                    model="nomic-embed-text",
                    input=st.session_state.pdf_chunks
                )

                st.session_state.pdf_embeddings = result["embeddings"]

                st.success("PDF Embeddings Generated Successfully!")

                st.write(
                    "Total Embeddings:",
                    len(result["embeddings"])
                )

                st.write(
                    "Vector Dimensions:",
                    len(result["embeddings"][0])
                )

            except Exception as e:
                st.error(f"Embedding Error: {e}")

        else:
            st.warning("Please upload a readable PDF first.")

    # PDF Status
    if st.session_state.pdf_embeddings:
        st.caption("PDF is ready for questions.")

    elif st.session_state.pdf_text:
        st.caption("Generate embeddings to ask PDF questions.")

    st.divider()

    st.write("Your personal AI chatbot.")

    # Save a Memory
    with st.expander("Save a Memory"):

        memory_input = st.text_input(
            "Enter information to remember",
            key="memory_input"
        )

        if st.button("Save Memory"):

            if memory_input.strip():

                try:
                    save_memory(memory_input)

                    st.success("Memory saved successfully!")

                    st.session_state.memory_input = ""

                except Exception as e:
                    st.error(f"Memory Error: {e}")

            else:
                st.warning("Please enter a memory.")

    # Search Chat History
    search_query = st.text_input(
        "🔍 Search Chat History",
        placeholder="Search your messages..."
    )

    st.divider()

    # Clear Chat
    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    # Download Chat History
    chat_text = ""

    for message in st.session_state.messages:

        chat_text += (
            f"{message['role']}: "
            f"{message['content']}\n\n"
        )

    st.download_button(
        label="📥 Download Chat History",
        data=chat_text,
        file_name="chat_history.txt",
        mime="text/plain",
        use_container_width=True
    )


# Main Chatbot Interface
st.title("My AI Chatbot")

st.markdown(
    '<p class="subtitle">Ask me anything. I am here to help!</p>',
    unsafe_allow_html=True
)


# Display Extracted PDF Text
if st.session_state.pdf_text:

    with st.expander("📄 View Extracted PDF Text"):

        st.text(st.session_state.pdf_text[:3000])


# Display Chat History
if search_query:

    for message in st.session_state.messages:

        if search_query.lower() in message["content"].lower():

            st.write(f"**{message['role'].capitalize()}:**")
            st.markdown(message["content"])

else:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])


# Chat Input
if prompt := st.chat_input("Type your message here..."):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                system_prompt = """
                You are a professional AI assistant.

                Give clear, formal, and well-structured answers.
                Use appropriate technical terms.
                Explain concepts with examples whenever helpful.
                """

                # RAG: Retrieve Relevant PDF Chunks
                if (
                    st.session_state.pdf_embeddings
                    and st.session_state.pdf_chunks
                ):

                    question_result = embed(
                        model="nomic-embed-text",
                        input=prompt
                    )

                    question_embedding = question_result["embeddings"][0]

                    scores = []

                    for i, chunk_embedding in enumerate(
                        st.session_state.pdf_embeddings
                    ):

                        score = cosine_similarity(
                            question_embedding,
                            chunk_embedding
                        )

                        scores.append((score, i))

                    scores.sort(reverse=True)

                    top_chunks = []

                    for score, index in scores[:3]:

                        top_chunks.append(
                            st.session_state.pdf_chunks[index]
                        )

                    retrieved_context = "\n\n".join(top_chunks)

                    system_prompt += f"""

                    Answer the user's question using the following
                    retrieved PDF content.

                    If the answer is not available in this content,
                    say so clearly.

                    PDF Context:
                    {retrieved_context}

                    """

                # Retrieve Relevant Long-Term Memories
                memory_results = search_memory(prompt)

                memory_context = "\n".join(memory_results)

                system_prompt_with_memory = f"""
                {system_prompt}

                Relevant information from previous conversations:
                {memory_context}

                Use this information when relevant to the user's question.

                PDF ANSWERING INSTRUCTIONS:

                When information from an uploaded PDF is provided in the conversation:

                1. First, answer using information from the PDF.
                2. Create a heading called "From Your PDF".
                3. Under this heading, explain the relevant information in simple language.
                4. Create another heading called "Additional Information".
                5. Under this heading, provide useful extra explanations from your general knowledge.
                6. Clearly distinguish PDF information from additional knowledge.
                7. Never claim that additional knowledge came from the PDF.
                8. If the PDF does not contain the answer, clearly say so.

                If no PDF information is provided, answer normally without forcing these headings.
                """

                 # Keep Latest 10 Messages
                recent_messages = st.session_state.messages[-10:]

                # Prepare Messages for Ollama
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt_with_memory
                    }
                ] + recent_messages

                # Generate Response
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
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                st.error(f"Error: {e}")
