from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from contact_rag import Contact, ContactIntelligenceSystem

app = FastAPI(title="Multi-Query Hybrid Contact RAG API", version="1.0.0")
crm = ContactIntelligenceSystem()


class NoteRequest(BaseModel):
    note: str
    touch_date: Optional[str] = None


class QueryRequest(BaseModel):
    question: str
    org_filter: Optional[str] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "contacts_count": len(crm.contacts)}


@app.post("/contacts")
def create_or_update_contact(contact: Contact) -> dict:
    saved = crm.upsert_contact(contact)
    return {"status": "indexed", "contact": saved}


@app.post("/contacts/{contact_id}/notes")
def log_note(contact_id: str, req: NoteRequest) -> dict:
    try:
        updated = crm.add_interaction_note(contact_id, req.note, req.touch_date)
        return {"status": "note_added", "contact": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/contacts/ask")
def search_contacts(req: QueryRequest) -> dict:
    return crm.ask(req.question, org_filter=req.org_filter)
