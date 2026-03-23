# PDF → chunks → DB using batching 


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import os
from config import *
from time import sleep
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
# from langchain_mistralai import MistralAIEmbeddings

def ingest_pdf(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(docs)

    for i, doc in enumerate(chunks):
        doc.metadata["source"] = os.path.basename(file_path).split(".")[0]
        doc.metadata["page"] = doc.metadata.get("page", "unknown")
        doc.metadata["chunk_id"] = f"chunk_{i}"

    # embeddings = MistralAIEmbeddings(
    #     model=EMBEDDING_MODEL,
    #     api_key=os.getenv('MISTRAL_API_KEY')
    # )
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        api_key=os.getenv('HF_TOKEN')
    )

    db = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i+BATCH_SIZE]

    success = False
    for attempt in range(3):
        try:
            db.add_documents(batch)
            sleep(1)
            success = True
            break
        except Exception as e:
            print(f"Retry {attempt+1} failed:", e)
            sleep(2)

    if not success:
        print("Skipping batch due to repeated failure")


    return db, chunks



