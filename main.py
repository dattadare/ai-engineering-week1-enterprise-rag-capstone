import io
import os
from contextlib import asynccontextmanager
import psycopg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from openai import AsyncOpenAI
from pgvector.psycopg import register_vector
from pydantic import BaseModel
from pypdf import PdfReader

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ragdb")

client = AsyncOpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key="ollama",
)


def get_db_connection():
    conn = psycopg.connect(DB_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


@asynccontextmanager
async def lifespan(app: FastAPI):
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks_v2 (
                id SERIAL PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                source TEXT NOT NULL,
                page INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding vector(768) NOT NULL,
                search_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
            );
            """
        )
    yield


app = FastAPI(title="Enterprise Multi-Tenant Hybrid RAG API", lifespan=lifespan)


class AskRequest(BaseModel):
    tenant_id: str
    question: str
    top_k: int = 3


class RAGResponse(BaseModel):
    answer: str
    is_answerable: bool
    cited_source: str


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunk = text[i : i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


async def get_embedding(text: str) -> list[float]:
    response = await client.embeddings.create(
        model="nomic-embed-text",
        input=text,
    )
    return response.data[0].embedding


@app.get("/health")
def health_check():
    try:
        with get_db_connection() as conn:
            conn.execute("SELECT 1")
        return {"status": "healthy", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}")


@app.post("/ingest-pdf")
async def ingest_pdf(
    tenant_id: str = Form(...),
    file: UploadFile = File(...),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted PDF: {exc}")

    chunks_added = 0
    with get_db_connection() as conn:
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            page_chunks = chunk_text(page_text)

            for chunk in page_chunks:
                vector = await get_embedding(chunk)
                conn.execute(
                    """
                    INSERT INTO document_chunks_v2 (tenant_id, source, page, content, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (tenant_id, file.filename, page_num, chunk, vector),
                )
                chunks_added += 1

        if chunks_added == 0:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in PDF (scanned image-only PDFs are not supported).",
            )

        tenant_rows = conn.execute(
            "SELECT COUNT(*) FROM document_chunks_v2 WHERE tenant_id = %s",
            (tenant_id,),
        ).fetchone()[0]

    return {
        "tenant_id": tenant_id,
        "filename": file.filename,
        "pages_processed": len(reader.pages),
        "chunks_added": chunks_added,
        "total_for_tenant": tenant_rows,
    }


@app.delete("/tenants/{tenant_id}")
def delete_tenant_data(tenant_id: str):
    with get_db_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM document_chunks_v2 WHERE tenant_id = %s",
            (tenant_id,),
        ).rowcount
    return {"tenant_id": tenant_id, "chunks_deleted": deleted}


@app.post("/ask", response_model=RAGResponse)
async def ask_question(request: AskRequest):
    query_embedding = await get_embedding(request.question)

    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                source,
                page,
                content,
                (0.7 * (1 - (embedding <=> %s::vector))) +
                (0.3 * ts_rank(search_tsv, websearch_to_tsquery('english', %s))) AS hybrid_score
            FROM document_chunks_v2
            WHERE tenant_id = %s
            ORDER BY hybrid_score DESC
            LIMIT %s;
            """,
            (query_embedding, request.question, request.tenant_id, request.top_k),
        ).fetchall()

    if not rows:
        return RAGResponse(
            answer=f"No documents found for tenant '{request.tenant_id}'. Please upload a PDF first.",
            is_answerable=False,
            cited_source="None",
        )

    context_blocks = [
        f"[Source: {source}, Page {page}]: {content}"
        for source, page, content, _ in rows
    ]
    context_text = "\n\n".join(context_blocks)
    top_source = f"{rows[0][0]}, Page {rows[0][1]}"

    completion = await client.beta.chat.completions.parse(
        model="llama3.2:3b",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful enterprise document assistant. Read the Context carefully.\n"
                    "- If the Context is completely unrelated to the Question (for example, asking about Mars when the document is about company policies), set is_answerable=false and say the documents do not contain that information.\n"
                    "- Otherwise, if ANY sentence in the Context relates to the Question (including synonyms like 'money back' = 'refund'), you MUST set is_answerable=true and write a clear, complete sentence quoting the exact numbers, dollar amounts, days, and IDs from the Context."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {request.question}",
            },
        ],
        response_format=RAGResponse,
    )
    parsed = completion.choices[0].message.parsed
    parsed.cited_source = top_source if parsed.is_answerable else "None"
    return parsed
