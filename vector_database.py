
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import tempfile
import os


# Load PDF
def load_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    return loader.load()


# Split into chunks
def create_chunks(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return text_splitter.split_documents(documents)


# Embedding model
def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# Create FAISS DB from uploaded file
def create_db_from_uploaded_file(uploaded_file):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        # Save uploaded PDF
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name

    try:

        # Step 1: Load PDF
        documents = load_pdf(temp_path)

        print("Total documents loaded:", len(documents))

        # Step 2: Remove empty pages
        documents = [
            doc for doc in documents
            if doc.page_content and doc.page_content.strip()
        ]

        if not documents:
            raise ValueError(
                "No readable text found in PDF. "
                "Please upload a PDF containing selectable text."
            )

        # Step 3: Split into chunks
        chunks = create_chunks(documents)

        print("Total chunks generated:", len(chunks))

        # Step 4: Check chunks
        if not chunks:
            raise ValueError(
                "No chunks generated from PDF."
            )

        # Step 5: Create embeddings and FAISS database
        embedding_model = get_embedding_model()

        db = FAISS.from_documents(
            chunks,
            embedding=embedding_model
        )

        print("FAISS database created successfully!")

        return db

    finally:

        # Remove temporary PDF
        if os.path.exists(temp_path):
            os.remove(temp_path)
