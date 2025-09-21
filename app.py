import streamlit as st
import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import google.generativeai as genai

# --- New Imports for OCR and DOCX ---
from PIL import Image # For image processing
import pytesseract # Python wrapper for Tesseract OCR
import io # To handle image bytes
from docx import Document # For DOCX file processing

# --- Tesseract OCR Configuration ---
# IMPORTANT: Specify the path to your Tesseract executable here.
# For Ubuntu, it's typically '/usr/bin/tesseract'.
# If Tesseract is not found, you might need to adjust this path
# or ensure Tesseract is correctly installed and in your system's PATH.
pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'


# --- 1. Configure Google Gemini API Key ---
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

# --- 2. Document Ingestion & Processing Functions ---

def extract_text_from_pdf(pdf_path):
    """
    Extracts text content page by page from a PDF file, including text from images via OCR.
    Each page's text is stored along with its corresponding page number (metadata).
    """
    st.info(f"Processing PDF: {pdf_path}")
    page_texts = []
    try:
        with open(pdf_path, 'rb') as file:
            reader = PdfReader(file)
            for i, page in enumerate(reader.pages):
                combined_page_text = ""
                
                # 1. Extract selectable text directly
                selectable_text = page.extract_text()
                if selectable_text:
                    combined_page_text += selectable_text + "\n"
                
                # 2. Extract text from images on the page using OCR
                for image_obj in page.images:
                    try:
                        image_bytes = image_obj.data
                        img = Image.open(io.BytesIO(image_bytes))
                        ocr_text = pytesseract.image_to_string(img)
                        if ocr_text:
                            combined_page_text += "\n[OCR Text from Image]:\n" + ocr_text + "\n"
                    except Exception as img_e:
                        st.warning(f"Could not process image on page {i + 1} for OCR: {img_e}")
                        
                if combined_page_text.strip():
                    page_texts.append({"page_content": combined_page_text.strip(), "page_number": i + 1})
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return []
    return page_texts

def extract_text_from_docx(docx_path):
    """
    Extracts text from a DOCX file. DOCX files do not have inherent page numbers
    in the same way PDFs do, so we treat it as one continuous document.
    """
    st.info(f"Processing DOCX: {docx_path}")
    try:
        doc = Document(docx_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        # For DOCX, we assign a single "page number" (e.g., 1) as it's a continuous flow.
        # More advanced logic could be added for section numbers if needed.
        return [{"page_content": "\n".join(full_text), "page_number": 1}]
    except Exception as e:
        st.error(f"Error extracting text from DOCX: {e}")
        return []

def extract_text_from_txt(txt_path):
    """
    Extracts text from a plain TXT file.
    """
    st.info(f"Processing TXT: {txt_path}")
    try:
        with open(txt_path, 'r', encoding='utf-8') as file:
            content = file.read()
        # For TXT, we assign a single "page number" (e.g., 1) as it's a continuous flow.
        return [{"page_content": content, "page_number": 1}]
    except Exception as e:
        st.error(f"Error extracting text from TXT: {e}")
        return []

def chunk_text(page_texts, chunk_size=2000, chunk_overlap=400):
    """
    Breaks down extracted page texts into smaller, overlapping chunks.
    This helps manage the LLM's context window and improve retrieval relevance.
    Page number/logical part metadata is preserved for each chunk.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = []
    for page_data in page_texts:
        content = page_data["page_content"]
        page_number = page_data["page_number"] # This will be 1 for DOCX/TXT, actual for PDF
        page_chunks = text_splitter.create_documents([content])
        for chunk in page_chunks:
            chunk.metadata["page_number"] = page_number
            chunks.append(chunk)
    return chunks

# --- 3. Vector Database Setup (ChromaDB) Functions ---

@st.cache_resource
def load_resources():
    st.write("Loading embedding model and connecting to knowledge base...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="textbook_chunks")
    st.write("Resources loaded!")
    return embedding_model, client, collection

embedding_model, client, collection = load_resources()

def add_chunks_to_vector_db(chunks, embedding_model, collection):
    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        ids.append(f"chunk_{i}")
        documents.append(chunk.page_content)
        metadatas.append(chunk.metadata)

    embeddings = embedding_model.encode(documents).tolist()

    try:
        collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        st.success(f"Successfully added {len(documents)} chunks to the knowledge base.")
    except Exception as e:
        st.error(f"Error adding chunks to vector database: {e}")

# --- 4. Retrieval Component Function ---

def retrieve_chunks(query_text, embedding_model, collection, n_results=5):
    query_embedding = embedding_model.encode([query_text]).tolist()
    
    retrieved_data = []
    try:
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=['documents', 'metadatas']
        )
        
        if results and results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                doc_content = results['documents'][0][i]
                metadata = results['metadatas'][0][i]
                page_number = metadata.get("page_number", "N/A")
                retrieved_data.append({
                    "content": doc_content,
                    "page_number": page_number
                })
        return retrieved_data
    except Exception as e:
        st.error(f"Error retrieving chunks from vector database: {e}")
        return []

# --- 5. LLM Integration (Generation) Function ---

def generate_answer_with_rag(query, retrieved_data):
    context_str = ""
    for item in retrieved_data:
        context_str += f"--- Page {item['page_number']} ---\n{item['content']}\n\n"

    prompt = f"""
    You are an intelligent assistant for a textbook. Your goal is to provide clear, concise, and easy-to-understand answers.
    Use ONLY the following provided context to answer the user's question.
    If the answer is not fully present in the context, state that you cannot find the complete answer in the provided text.
    Present your answer in well-formed paragraphs.
    When citing information, always include the page number from the context where the information was found, for example: (Page X).

    Context:
    {context_str}

    Question: {query}

    Answer:
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash-preview-05-20')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred while generating the answer from the LLM: {e}"

# --- 6. Streamlit User Interface (UI) Layout ---

st.title("📚 Textbook Q&A with RAG")
st.markdown("Upload your PDF, DOCX, or TXT documents, then ask questions to get answers grounded in your content, with page citations!")

# File Uploader section
st.header("1. Upload Your Document")
# MODIFIED: Accepts multiple file types
uploaded_file = st.file_uploader("Choose a file (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], key="file_uploader")

if uploaded_file is not None:
    # Determine file type based on extension
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    temp_file_path = f"./temp_{uploaded_file.name}"

    try:
        # Save the uploaded file temporarily
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.read())

        page_texts = []
        if file_extension == ".pdf":
            page_texts = extract_text_from_pdf(temp_file_path)
        elif file_extension == ".docx":
            page_texts = extract_text_from_docx(temp_file_path)
        elif file_extension == ".txt":
            page_texts = extract_text_from_txt(temp_file_path)
        else:
            st.error("Unsupported file type uploaded.")
            page_texts = [] # Ensure page_texts is empty for unsupported types

        if page_texts:
            chunks_with_metadata = chunk_text(page_texts)
            add_chunks_to_vector_db(chunks_with_metadata, embedding_model, collection)
            st.success(f"Document '{uploaded_file.name}' processed and added to knowledge base! Total chunks: {len(chunks_with_metadata)}")
        else:
            st.warning(f"Could not extract any text from '{uploaded_file.name}'. Please check the file content.")

    except Exception as e:
        st.error(f"Failed to process document: {e}")
    finally:
        # Always clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

st.markdown("---")

# Question Answering section
st.header("2. Ask a Question")
user_question = st.text_input("Enter your question about the uploaded document:", key="user_question_input")

if user_question:
    if collection.count() == 0:
        st.warning("Please upload a document first to enable question answering. Your knowledge base is empty.")
    else:
        with st.spinner("Searching for relevant information and generating answer..."):
            retrieved_data = retrieve_chunks(user_question, embedding_model, collection)
            if not retrieved_data:
                st.info("No relevant information found in the uploaded documents for your question. Try rephrasing or uploading a more relevant document.")
            else:
                answer = generate_answer_with_rag(user_question, retrieved_data)
                st.write("### ✅ Answer:")
                st.write(answer)

                with st.expander("🔍 See Retrieved Context (for debugging)"):
                    if retrieved_data:
                        for i, item in enumerate(retrieved_data):
                            st.write(f"**Chunk {i+1} from Page {item['page_number']}**")
                            st.code(item['content'][:500] + ("..." if len(item['content']) > 500 else ""))
                    else:
                        st.write("No context was retrieved.")

st.markdown("---")
st.caption("Developed using RAG, ChromaDB, Sentence-Transformers, Google Gemini API, Tesseract OCR (for PDFs), python-docx, and Streamlit.")

