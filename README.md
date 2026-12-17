# AI Chatbot Using Python, Ollama & Generative AI

An interactive AI chatbot built using Python, Streamlit, and locally running Large Language Models (LLMs) through Ollama. The project combines conversational AI, Retrieval-Augmented Generation (RAG), PDF question answering, and SQLite-based long-term memory.

## 🚀 Project Overview

This project demonstrates how Generative AI can be used to build an intelligent chatbot that answers general questions, retrieves information from uploaded PDF documents, and remembers useful information from previous conversations.

The chatbot uses Llama 3.2 for response generation and Nomic Embed Text for creating text embeddings.

## ✨ Features

- **AI Chat Interface:** Interactive chatbot built using Streamlit.
- **Generative AI:** Uses Llama 3.2 through Ollama to generate responses.
- **PDF Upload:** Upload PDF documents and extract their text.
- **Text Chunking:** Divide extracted PDF text into smaller chunks for efficient retrieval.
- **Embedding Generation:** Convert PDF chunks into numerical vectors using Nomic Embed Text.
- **Similarity-Based Retrieval:** Use cosine similarity to find relevant information from PDF documents.
- **RAG-Based Question Answering:** Generate answers using relevant PDF content.
- **Additional Information:** Separate information retrieved from the PDF from additional AI-generated explanations.
- **Long-Term Memory:** Store useful information in an SQLite database and retrieve relevant memories during conversations.
- **Chat History:** View, search, clear, and download conversation history.

## 🛠️ Technologies Used

- Python
- Streamlit
- Ollama
- Llama 3.2
- Nomic Embed Text
- NumPy
- SQLite
- PyPDF

## 🧠 RAG Workflow

1. Upload a PDF document.
2. Extract text from the PDF using PyPDF.
3. Divide the extracted text into smaller chunks.
4. Generate embeddings using Nomic Embed Text.
5. Convert the user's question into an embedding.
6. Calculate cosine similarity to retrieve relevant PDF chunks.
7. Pass the retrieved information to Llama 3.2.
8. Generate a contextual answer with separate PDF information and additional explanations.

AI_chatbot/
│
├── venv/
├── app.py
├── chatbot.py
├── test_ollama.py
├── requirements.txt
├── README.md
├── .gitignore
└── chatbot_memory.db  (local database - not uploaded)
```

**Note:** `chatbot_memory.db` is created locally when the application runs and is excluded from GitHub.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/gargprachi12/AI-Chatbot-Using-Ollama.git
```

### 2. Navigate to the project folder

```bash
cd AI-Chatbot-Using-Ollama
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Install and run Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Make sure the Ollama service is running.

### 7. Run the application

```bash
streamlit run app.py
```

The chatbot will open in your browser.

## 🎯 Learning Outcomes

Through this project, I have gained practical experience with:

- Python programming and libraries.
- Generative AI and Large Language Models.
- Prompt engineering.
- Text chunking and embeddings.
- Semantic search and cosine similarity.
- Retrieval-Augmented Generation (RAG).
- SQLite database integration.
- Building interactive applications using Streamlit.
- Integrating locally running AI models through Ollama.

## 🔮 Future Enhancements

- Display PDF source references in chatbot answers.
- Improve conversational memory management.
- Support multiple PDF documents.
- Improve retrieval accuracy.
- Add more advanced RAG capabilities.

## 👩‍💻 Author

**Prachi Garg**

Aspiring AI / Generative AI Intern

GitHub: https://github.com/gargprachi12