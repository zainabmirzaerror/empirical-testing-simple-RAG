import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Configure Streamlit page
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("Simple Retrieval-Augmented Generation (RAG) System")

# Initialize models and databases
@st.cache_resource
def get_embeddings():
    # sentence-transformers/all-MiniLM-L6-v2 is a small, local and free embedding model
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_llm(api_key):
    # Gemini 1.5 Flash via chat models
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.0,
        convert_system_message_to_human=True
    )

def get_vectorstore():
    # Attempt to load existing persistent ChromaDB and return as retriever if it exists
    embeddings = get_embeddings()
    if os.path.exists("./chroma_db"):
        return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    return None

if "retriever" not in st.session_state:
    existing_store = get_vectorstore()
    if existing_store:
        st.session_state.retriever = existing_store.as_retriever(search_kwargs={"k": 3})

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")
    gemini_api_key = st.text_input("Gemini API Key", type="password", help="Get a free key from Google AI Studio")
    
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None and gemini_api_key:
        if st.button("Process & Index Document"):
            with st.spinner("Extracting text and building vector store..."):
                # Save to a temporary file for PyPDFLoader
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tf:
                    tf.write(uploaded_file.getbuffer())
                    temp_path = tf.name
                
                try:
                    # 1. Document Extraction
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    
                    # 2. Text Splitting
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                    splits = text_splitter.split_documents(docs)
                    
                    # 3. Embeddings & Persistent Vector Store Initialization
                    embeddings = get_embeddings()
                    vectorstore = Chroma.from_documents(
                        documents=splits, 
                        embedding=embeddings,
                        persist_directory="./chroma_db"
                    )
                    
                    # 4. Attach to session state
                    st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                    st.success("Document indexed successfully! You can now start querying.")
                except Exception as e:
                    st.error(f"Error processing document: {e}")
                finally:
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
    elif not gemini_api_key:
        st.warning("Please enter your Gemini API Key to enable upload and chat.")


# --- Main Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your uploaded document"):
    if not gemini_api_key:
        st.error("Please provide your Gemini API Key in the sidebar.")
        st.stop()
        
    if "retriever" not in st.session_state:
        st.warning("Please upload and index a document first before querying.")
    else:
        # Add user's question to the dialogue
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    # Initialize LLM
                    llm = get_llm(gemini_api_key)
                    
                    # Restrict answering logic to context ONLY
                    system_prompt = (
                        "You are an assistant for question-answering tasks. "
                        "Use ONLY the following pieces of retrieved context to answer the question. "
                        "If the answer cannot be found in the context, explicitly state that you don't know, "
                        "do not try to make up an answer."
                        "\n\nContext:\n{context}"
                    )
                    
                    prompt_template = ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        ("human", "{input}"),
                    ])
                    
                    # Chain construction
                    question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
                    rag_chain = create_retrieval_chain(st.session_state.retriever, question_answer_chain)
                    
                    # Execution & Streaming UI
                    answer = ""
                    response_placeholder = st.empty()
                    
                    for chunk in rag_chain.stream({"input": prompt}):
                        if "answer" in chunk:
                            answer += chunk["answer"]
                            response_placeholder.markdown(answer + "▌")
                            
                    # Final clean render
                    response_placeholder.markdown(answer)
                    
                    # Push to message history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    st.error(f"Error during retrieval/generation chain: {e}")
