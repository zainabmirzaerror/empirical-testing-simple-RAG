# Simple RAG Chatbot

This project is a Retrieval-Augmented Generation (RAG) educational system built with Streamlit, LangChain, and Google Gemini. It allows users to upload PDF documents, parse and index their text locally, and converse directly with the contents of the document using an advanced Large Language Model.

## Features

- **Document Ingestion**: Upload PDF files directly via the Streamlit sidebar.
- **Local Embeddings**: Leverages HuggingFace's `all-MiniLM-L6-v2` embedding model locally to encode document chunks securely without external API calls for embeddings.
- **Generative AI Responses**: Uses Google's `gemini-1.5-flash` model to analyze document vectors and answer questions.
- **Persistent Vector Store**: Uses Chroma database locally (`./chroma_db`) to store embeddings so you do not need to re-index the same document on every restart.
- **Streaming Chat UI**: The chatbot interface streams responses continuously for a dynamic and interactive user experience.

## Technology Stack

- **UI Framework**: [Streamlit](https://streamlit.io/)
- **Orchestration**: [LangChain](https://www.langchain.com/)
- **Generative Model**: Google Gemini (`langchain-google-genai`)
- **Embeddings**: `sentence-transformers` via HuggingFace
- **Vector Database**: [ChromaDB](https://www.trychroma.com/)
- **PDF Parsing**: `pypdf`

## Prerequisites

- Python 3.8 to 3.11 recommended.
- A **Gemini API Key**. You can obtain a free AI key from [Google AI Studio](https://aistudio.google.com/).

## Installation & Setup

1. **Verify your working directory**
   Ensure you are in the root directory of this project in your terminal.

2. **Create a Virtual Environment**
   It's strongly recommended to use a virtual environment so dependencies don't conflict with system-level packages.
   ```bash
   python -m venv venv
   ```

3. **Activate the Environment**
   - **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt)**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - **macOS / Linux**:
     ```bash
     source venv/bin/activate
     ```

4. **Install Dependencies**
   Install all the packages specified in the `requirements.txt` file.
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

> **Note on `ModuleNotFoundError`**: If you see errors like `No module named 'langchain_community'` or similar import failures, it usually means the app is not running via your virtual environment. Please ensure you have activated `venv` per step 3 above before running the app.

Once the environment is active and dependencies are installed, start the app with:

```bash
streamlit run app.py
```

### Usage Steps:
1. When the app launches in your browser, look at the left sidebar.
2. Enter your **Gemini API Key**.
3. Upload a **PDF File**.
4. Click **"Process & Index Document"** and wait for the "success" message.
5. Use the chat input at the bottom to ask questions, and the model will draw from the retrieved context of your document to answer!
