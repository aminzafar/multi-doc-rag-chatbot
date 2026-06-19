import os
import shutil
import warnings
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

warnings.filterwarnings("ignore")

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

print("Loading Embeddings model...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embeddings model ready.")


class AppState:
    vector_store = None
    qa_chain = None

app_state = AppState()
app = FastAPI()


def load_document(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in [".docx", ".doc"]:
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    # Create a temp directory to store uploaded files for LangChain loaders
    os.makedirs("temp_uploads", exist_ok=True)
    all_documents = []

    try:
        for file in files:
            file_path = f"temp_uploads/{file.filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            docs = load_document(file_path)
            all_documents.extend(docs)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing files: {str(e)}")
    finally:
        if os.path.exists("temp_uploads"):
            shutil.rmtree("temp_uploads")

    if not all_documents:
        raise HTTPException(status_code=400, detail="No text extracted from files.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_documents)
    
    app_state.vector_store = FAISS.from_documents(chunks, embeddings)

    llm = Ollama(model="llama3.2")
    system_prompt = (
        "Use only the context below to answer the question. "
        "If the answer is not in the context, say 'I could not find this in the provided documents.' "
        "You are allowed to make logical deductions based on provided information."
        "Do not make up information.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    app_state.qa_chain = create_retrieval_chain(
        app_state.vector_store.as_retriever(search_kwargs={"k": 4}),
        document_chain
    )

    return {"message": f"Successfully processed {len(files)} document(s)."}

class ChatRequest(BaseModel):
    question: str

@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Empty question.")
    
    if app_state.qa_chain is None:
        raise HTTPException(status_code=400, detail="Please upload documents first.")

    try:
        result = app_state.qa_chain.invoke({"input": request.question})
        answer = result["answer"].strip()
        
        sources = set()
        for doc in result["context"]:
            source = doc.metadata.get("source", "")
            if source:
                sources.add(os.path.basename(source))
                
        return {"answer": answer, "sources": list(sources)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")