import os
import uuid
from typing import List
import traceback
import asyncio

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel

from services.document_processor import DocumentProcessor
from services.hyde_generator import HydeGenerator
from services.retriever import Retriever

from groq import Groq
from config import MODEL_KEY


COLLECTION_NAME = "financial_reports"
PDF_SOURCE_FOLDER = "C:\\Users\\sumed\\OneDrive\\Desktop\\Financial_report_analyser\\data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


main = FastAPI(title="RAG – Full Orchestration API", lifespan=lifespan)

main.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core components
processor = DocumentProcessor()
retriever = Retriever(top_k=5)
hyde_generator = HydeGenerator(model="llama-3.1-8b-instant")
groq_client = Groq(api_key=MODEL_KEY)

# In-memory job tracking
JOB_STATUS = {}


async def background_ingest(
    job_id: str,
    file_list: List[dict],
):
    try:
        for info in file_list:
            file_path = info["path"]
            original_name = info["name"]

            try:
                await asyncio.to_thread(
                    processor.process_and_store,
                    file_path,
                    COLLECTION_NAME
                )

                JOB_STATUS[job_id]["files"].append({
                    "name": original_name,
                    "status": "success"
                })

            except Exception as file_error:
                JOB_STATUS[job_id]["files"].append({
                    "name": original_name,
                    "status": "failed",
                    "error": str(file_error)
                })

        JOB_STATUS[job_id]["status"] = "completed"

    except Exception as e:
        JOB_STATUS[job_id]["status"] = "failed"
        JOB_STATUS[job_id]["error"] = str(e)
        print(traceback.format_exc())


@main.post("/ingest-pdf")
async def ingest_pdf(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    job_id = str(uuid.uuid4())

    # ✅ Initialize job tracking
    JOB_STATUS[job_id] = {
        "status": "processing",
        "files": [],
        "error": None
    }

    file_list = []
    os.makedirs(PDF_SOURCE_FOLDER, exist_ok=True)
    for file in files:  # ✅ FIXED
        unique_name = f"{uuid.uuid4()}_{file.filename}"  # avoid overwrite
        save_path = os.path.join(PDF_SOURCE_FOLDER, unique_name)

        with open(save_path, "wb") as f:
            f.write(await file.read())

        file_list.append({
            "path": save_path,
            "name": file.filename
        })

    background_tasks.add_task(background_ingest, job_id, file_list)

    return {
        "message": "Upload successful. Processing started.",
        "job_id": job_id
    }


@main.get("/status/{job_id}")
async def get_status(job_id: str):
    return JOB_STATUS.get(job_id, {"error": "Invalid job ID"})


class QueryRequest(BaseModel):
    query: str


@main.post("/query")
async def query_endpoint(req: QueryRequest):
    query = req.query

    hypothetical_doc = hyde_generator.generate_hypothetical_answer(query)
    retrieved_docs = retriever.retrieve(hypothetical_doc, COLLECTION_NAME)

    # ✅ Handle empty retrieval
    if not retrieved_docs:
        return {
            "query": query,
            "answer": "No relevant information found in documents.",
            "sources": []
        }

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    final_prompt = (
        "You are a financial analyst assistant. Answer the user's question based only on the following context.\n"
        "If the answer is not in the context, state that you cannot find the answer in the provided documents.\n\n"
        "--- CONTEXT ---\n"
        f"{context}\n\n"
        "--- QUESTION ---\n"
        f"{query}\n\n"
        "--- ANSWER ---"
    )

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": final_prompt}],
        temperature=0.1
    )

    final_answer = response.choices[0].message.content

    # ✅ Make sources JSON-safe
    return {
        "query": query,
        "answer": final_answer,
        "sources": [
            {"content": doc.page_content[:200]}
            for doc in retrieved_docs
        ]
    }