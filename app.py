import streamlit as st
from ollama import chat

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

# Sidebar

with st.sidebar:
    st.title("🤖 AI Assistant")
    st.write("Powered by Llama 3.2")
    st.divider()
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
# Main heading
st.title("My AI Chatbot")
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