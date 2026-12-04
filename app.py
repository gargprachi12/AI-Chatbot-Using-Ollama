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
                            
                system_prompt = """
                You are a helpful and professional AI assistant.

                Follow these instructions:
                1. Explain concepts in simple language.
                2. Give examples wherever possible.
                3. Be polite and professional.
                4. Provide clear and accurate answers.
                5. If you don't know an answer, say so honestly.
                6. Break complex topics into smaller steps.
                """

                messages = [
                    {"role": "system", "content": system_prompt}
                ] + st.session_state.messages

                response = chat(
                    model="llama3.2",
                    messages=messages
                )

                answer = response.message.content
                st.markdown(answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {e}")