import os
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

from retriever import CampusRetriever

load_dotenv()

HANDBOOK_PATH = os.getenv("HANDBOOK_PATH","campus_handbook.pdf")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

GROUNDED_SYSTEM_PROMPT = (
    "You are CampusHelp AI. Answer the student's question using ONLY the provided "
    "context. Cite the Chunk ID(s) used. If the answer is not in the context, reply: "
    "'I could not find this information in the campus handbook.'"
)

VANILLA_SYSTEM_PROMPT = (
    "You are a helpful college assistant. Answer the student's question concisely."
)

retriever: Optional[CampusRetriever] = None
llm_client: Optional[OpenAI] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, llm_client

    retriever = CampusRetriever(
        handbook_path=HANDBOOK_PATH,
        chunk_size=500,
        chunk_overlap=80,
        rebuild_index=False,
    )

    llm_client = OpenAI(
        base_url="http://localhost:11434/v1/",
        api_key="ollama",  
    )


    print(f"Backend ready | Model: {LLM_MODEL} | Chunks loaded: {len(retriever.chunks)}")
    yield

app = FastAPI(
    title="CampusHelp Backend",
    description="RAG API comparing No-RAG, Keyword, Semantic, and Hybrid retrieval.",
    version="1.0.0",
    lifespan=lifespan,
)

class AskRequest(BaseModel):
    query: str = Field(...,min_length=1,description="Question")
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = Field(
        default="hybrid",
        description="Retrieval strategy to use before calling the LLM",
    )

class SourceChunk(BaseModel):
    id: str
    text: str
    score: float

class AskResponse(BaseModel):
    query : str
    search_mode : str
    answer : str
    sources : List[SourceChunk]

def build_rag_user_prompt(query: str, chunks: List[dict]) -> str:
    
    context_blocks = [f"[{c['id']}]\n{c['text']}" for c in chunks]
    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        f"Context from the campus handbook:\n\n{context_str}\n\n"
        f"Student Question: {query}\n\n"
        "Remember: Answer ONLY using the context above, cite the Chunk ID(s) like [chunk_12], "
        "and if the context does not contain the answer, reply exactly: "
        "'I could not find this information in the campus handbook.'"
    )

@app.get("/health")
def health_check():
    
    return {
        "status": "ok",
        "model": LLM_MODEL,
        "chunks_indexed": len(retriever.chunks) if retriever else 0,
    }

@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    if retriever is None or llm_client is None:
        raise HTTPException(status_code=503, detail="Backend is still initializing.")

    query = request.query.strip()
    mode = request.search_mode

    
    if mode == "keyword":
        retrieved = retriever.keyword_search(query, k=3)
    elif mode == "semantic":
        retrieved = retriever.semantic_search(query, k=3)
    elif mode == "hybrid":
        retrieved = retriever.hybrid_search(query, k=3)
    else:  # "none" -> Vanilla LLM without RAG
        retrieved = []

    # 2. Build prompt messages
    if mode == "none":
        messages = [
            {"role": "system", "content": VANILLA_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        temperature = 0.7
    else:
        if not retrieved:
            return AskResponse(
                query=query,
                search_mode=mode,
                answer="I could not find this information in the campus handbook.",
                sources=[],
            )
        messages = [
            {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": build_rag_user_prompt(query, retrieved)},
        ]
        temperature = 0.1  # Low temperature keeps answers strictly factual

    # 3. Call the Hugging Face LLM via InferenceClient
    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=512,
            temperature=temperature,
        )
        answer = completion.choices[0].message.content.strip()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama API error: {exc}",
        )

    return AskResponse(
        query=query,
        search_mode=mode,
        answer=answer,
        sources=[SourceChunk(**chunk) for chunk in retrieved],
    )