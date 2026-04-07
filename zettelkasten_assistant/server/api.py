
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
from ..config import ZK_NOTES_DIR, ZK_DB_PATH, ZK_HOST, ZK_PORT, ZK_LLM_PROVIDER, OPENAI_API_KEY, OPENAI_API_BASE, ZK_SUMMARY_MAX_LENGTH, ZK_EMBEDDING_PROVIDER, ZK_EMBEDDING_MODEL, ZK_EMBEDDING_DIMENSIONS, ZK_EMBEDDING_BATCH_SIZE
from ..storage.repository import NoteRepository
from ..storage.database import ZKDB
from ..services.llm import LLMClient
from ..services.workflow import CEQRC
from ..services.embeddings import EmbeddingService
from ..services.search import HybridSearchService
from ..services.communities import CommunityService
from ..services.query_transform import QueryTransformService
from ..services.crag import CRAGService
from ..services.raptor import RAPTORService
from ..services.adaptive import AdaptiveRAGService
from ..services.graph_rag import GraphRAGService
from ..services.agentic_rag import AgenticRAGService
from ..models.note import Note
from ..storage.utils import inverse_link_type

app = FastAPI(title="Zettelkasten Assistant", version="0.1.0")

repo = NoteRepository(ZK_NOTES_DIR)
db = ZKDB(ZK_DB_PATH)
llm = LLMClient(provider=ZK_LLM_PROVIDER, api_key=OPENAI_API_KEY, api_base=OPENAI_API_BASE)
flow = CEQRC(repo, db, llm)

embeddings = EmbeddingService(
    provider=ZK_EMBEDDING_PROVIDER,
    model=ZK_EMBEDDING_MODEL,
    dimensions=ZK_EMBEDDING_DIMENSIONS,
)
search_svc = HybridSearchService(db=db, embeddings=embeddings, llm=llm)

communities_svc = CommunityService(db=db)
query_transform_svc = QueryTransformService(llm=llm, embeddings=embeddings)
crag_svc = CRAGService(llm=llm, search_svc=search_svc)
raptor_svc = RAPTORService(db=db, llm=llm, communities=communities_svc)

graph_rag_svc = GraphRAGService(db=db, search_svc=search_svc, communities=communities_svc)
adaptive_svc = AdaptiveRAGService(llm=llm, search_svc=search_svc, query_transform=query_transform_svc, crag=crag_svc)
agentic_svc = AgenticRAGService(llm=llm, search_svc=search_svc, query_transform=query_transform_svc, crag=crag_svc, graph_rag=graph_rag_svc)

class NoteIn(BaseModel):
    title: str
    body: str = ""
    summary: str = ""
    tags: Optional[List[str]] = []

class NoteOut(BaseModel):
    id: str
    title: str
    body: str
    summary: str
    tags: List[str]
    links: List[Dict[str, Any]]
    status: str

@app.post("/notes", response_model=NoteOut)
def create_note(n: NoteIn):
    note = flow.create_seed(n.title, n.body, n.tags or [])
    # Auto-generate summary if not provided
    if not n.summary and n.body:
        note.summary = llm.generate_summary(n.body, ZK_SUMMARY_MAX_LENGTH)
    else:
        note.summary = n.summary[:ZK_SUMMARY_MAX_LENGTH] if n.summary else ""
    repo.save(note); db.upsert_note(note)
    return NoteOut(id=note.id, title=note.title, body=note.body, summary=note.summary, tags=note.tags, links=note.links, status=note.status)

@app.get("/notes/{note_id}", response_model=NoteOut)
def get_note(note_id: str):
    try:
        note = repo.load(note_id)
        return NoteOut(id=note.id, title=note.title, body=note.body, summary=note.summary, tags=note.tags, links=note.links, status=note.status)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Note not found")

@app.put("/notes/{note_id}", response_model=NoteOut)
def update_note(note_id: str, n: NoteIn):
    try:
        note = repo.load(note_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Note not found")
    note.title = n.title or note.title
    note.body = n.body if n.body is not None else note.body
    note.tags = n.tags or []
    
    # Handle summary update/generation
    if n.summary:
        note.summary = n.summary[:ZK_SUMMARY_MAX_LENGTH]
    elif n.body != note.body:  # If body changed but no summary provided, regenerate
        note.summary = llm.generate_summary(note.body, ZK_SUMMARY_MAX_LENGTH)
    
    repo.save(note); db.upsert_note(note)
    return NoteOut(id=note.id, title=note.title, body=note.body, summary=note.summary, tags=note.tags, links=note.links, status=note.status)

@app.delete("/notes/{note_id}")
def delete_note(note_id: str):
    db.delete_note(note_id)
    repo.delete(note_id)
    return {"ok": True}

@app.get("/search")
def search(q: str, tag: Optional[str] = None, mode: str = "hybrid", top_k: int = 10,
           expand: bool = True, rerank: bool = True, alpha: float = 0.5):
    """Search notes. Modes: 'fts' (keyword), 'vector' (semantic), 'hybrid' (RRF fusion)."""
    if mode == "fts" and tag:
        return db.search(q, tag)
    results = search_svc.search(q, top_k=top_k, mode=mode, expand_query=expand, rerank=rerank, alpha=alpha)
    return results

@app.post("/notes/{note_id}/embed")
def embed_note(note_id: str):
    """Generate and store embedding for a note."""
    try:
        note = repo.load(note_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Note not found")
    text = f"{note.title}\n{note.body}"
    vector = embeddings.embed_text(text)
    db.upsert_embedding(note_id, vector)
    return {"ok": True, "dimensions": len(vector), "provider": embeddings.provider}


@app.post("/embeddings/backfill")
def backfill_embeddings():
    """Generate embeddings for all notes that don't have one yet."""
    notes = repo.list_all()
    embedded = 0
    skipped = 0
    for note in notes:
        # Check if already embedded (try to find in vec_notes)
        if db.vec_enabled:
            row = db.conn.execute("SELECT rowid FROM zettel WHERE id=?", (note.id,)).fetchone()
            if row:
                existing = db.conn.execute("SELECT rowid FROM vec_notes WHERE rowid=?", (row["rowid"],)).fetchone()
                if existing:
                    skipped += 1
                    continue
        text = f"{note.title}\n{note.body}"
        vector = embeddings.embed_text(text)
        db.upsert_embedding(note_id=note.id, vector=vector)
        embedded += 1
    return {"embedded": embedded, "skipped": skipped, "total": len(notes)}


@app.get("/search/context")
def search_with_context(q: str, top_k: int = 5):
    """Search and return formatted context for LLM injection."""
    results = search_svc.search(q, top_k=top_k)
    context = search_svc.get_context(q, results, max_notes=top_k)
    return {"query": q, "results": results, "context": context}

# ------------------- Community Detection -------------------

@app.get("/communities")
def list_communities(algorithm: str = "louvain", min_size: int = 2):
    """Detect and return note communities/clusters."""
    return communities_svc.detect_communities(algorithm=algorithm, min_size=min_size)


@app.get("/communities/{community_id}")
def get_community(community_id: int):
    """Get detailed info about a specific community."""
    result = communities_svc.get_community_summary(community_id)
    if not result:
        raise HTTPException(status_code=404, detail="Community not found")
    return result


@app.get("/notes/{note_id}/community")
def get_note_community(note_id: str):
    """Find which community a note belongs to."""
    result = communities_svc.get_note_community(note_id)
    if not result:
        return {"community": None}
    return {"community": result}


# ------------------- Query Transforms -------------------

@app.post("/query/hyde")
def hyde_transform(q: str, n_docs: int = 1):
    """Transform query using HyDE (Hypothetical Document Embeddings)."""
    result = query_transform_svc.hyde_transform(q, n_documents=n_docs)
    return result


@app.post("/query/step-back")
def step_back_transform(q: str):
    """Generate a broader version of the query."""
    broader = query_transform_svc.step_back_transform(q)
    return {"original": q, "step_back": broader}


@app.post("/query/decompose")
def decompose_query(q: str, n_subqueries: int = 3):
    """Decompose a complex query into sub-queries."""
    subqueries = query_transform_svc.decompose_query(q, n_subqueries=n_subqueries)
    return {"original": q, "subqueries": subqueries}


# ------------------- CRAG (Corrective RAG) -------------------

@app.get("/search/corrective")
def corrective_search(q: str, top_k: int = 10, mode: str = "hybrid",
                      max_attempts: int = 2):
    """Search with automatic correction for poor retrieval results."""
    result = crag_svc.search_with_correction(q, top_k=top_k, mode=mode,
                                             max_attempts=max_attempts)
    return result


# ------------------- RAPTOR Hierarchical Summaries -------------------

@app.get("/raptor/tree")
def raptor_tree(max_levels: int = 3):
    """Build and return the hierarchical summary tree."""
    return raptor_svc.build_tree(max_levels=max_levels)


@app.get("/raptor/search")
def raptor_search(q: str, top_k: int = 5):
    """Search summaries across all levels of the RAPTOR tree."""
    return raptor_svc.get_relevant_summaries(q, top_k=top_k)


# ------------------- Adaptive RAG -------------------

@app.get("/search/adaptive")
def adaptive_search(q: str, top_k: int = 10):
    """Adaptive search: classifies query complexity and routes to optimal strategy."""
    return adaptive_svc.search(q, top_k=top_k)


# ------------------- Graph RAG -------------------

@app.get("/search/graph")
def graph_search(q: str, max_hops: int = 3, max_notes: int = 5):
    """Graph-based search: traverses note graph from seed entities."""
    return graph_rag_svc.search(q, max_hops=max_hops, max_notes=max_notes)


# ------------------- Agentic RAG -------------------

@app.post("/search/agentic")
def agentic_search(q: str, top_k: int = 5, max_iterations: int = 3):
    """Agentic search: autonomous iterative retrieval loop."""
    result = agentic_svc.search(q, top_k=top_k, max_iterations=max_iterations)
    return result


class SummaryRequest(BaseModel):
    text: str

@app.post("/generate-summary")
def generate_summary(request: SummaryRequest):
    """Generate a summary for the given text within character limits."""
    summary = llm.generate_summary(request.text, ZK_SUMMARY_MAX_LENGTH)
    return {"summary": summary, "max_length": ZK_SUMMARY_MAX_LENGTH, "length": len(summary)}

@app.get("/notes/{note_id}/backlinks")
def backlinks(note_id: str):
    return db.backlinks(note_id)

class LinkIn(BaseModel):
    target_id: str
    type: str = "related"
    description: Optional[str] = ""

@app.post("/notes/{note_id}/links")
def create_link(note_id: str, l: LinkIn):
    inv = inverse_link_type(l.type)
    db.conn.execute("INSERT INTO link(source_id,target_id,type,inverse_type,description,created_at) VALUES(?,?,?,?,?,datetime('now'))",
                    (note_id, l.target_id, l.type, inv, l.description or ""))
    db.conn.commit()
    try:
        note = repo.load(note_id)
        if not any(x.get("to")==l.target_id for x in note.links):
            note.links.append({"to": l.target_id, "type": l.type})
            repo.save(note); db.upsert_note(note)
    except FileNotFoundError:
        pass
    return {"ok": True}

@app.post("/notes/{note_id}/ceqrc")
def run_ceqrc(note_id: str):
    try:
        note = repo.load(note_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Note not found")
    probe = flow.probe(note)
    note = flow.crystallize(note)
    results = flow.connect(note)
    return {"probe": probe, "metadata": results["metadata"], "link_suggestions": results["link_suggestions"]}

def main():
    uvicorn.run(app, host=ZK_HOST, port=ZK_PORT)

if __name__ == "__main__":
    main()
