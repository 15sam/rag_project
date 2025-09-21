# 📚 RAG-based Document Q&A System

An intelligent question-answering system that uses Retrieval-Augmented Generation (RAG) to provide grounded answers from custom documents. This application is built in Python and Streamlit, allowing users to upload documents and ask questions based on their content.

## ✨ Features

-   **Multi-Document Support**: Process and query PDF, DOCX, and TXT files.
-   **Image OCR**: Uses Tesseract OCR to extract text from images embedded in PDFs.
-   **Grounded Answers**: Generates answers using the Google Gemini API, strictly based on the content of the uploaded documents.
-   **Source Citations**: Cites the exact page number where the information was found in the source document.
-   **Persistent Knowledge Base**: Utilizes ChromaDB to store document embeddings locally, so data is saved between sessions.

## 🚀 Getting Started

Follow these steps to set up and run the project on your local machine.

### Prerequisites

-   Python 3.8+
-   Tesseract OCR (for image text extraction)
-   A Google Gemini API Key

**Installing Tesseract on Ubuntu**

Open your terminal and run the following command to install Tesseract OCR and its language packs:

```bash
sudo apt update
sudo apt install tesseract-ocr
