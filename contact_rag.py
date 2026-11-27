from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

load_dotenv()


class Contact(BaseModel):
    contact_id: str
    name: str
    role: str = ""
    org: str = ""
    email: str = ""
    phone: str = ""
    handle: str = ""
    tags: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
    last_contacted: str = Field(default_factory=lambda: str(date.today()))


def make_chunk_id(contact_id: str, text: str) -> str:
    return hashlib.sha256(f"{contact_id}\n{text}".encode("utf-8")).hexdigest()[:16]


def contact_to_documents(contact: Contact) -> List[Document]:
    """
    Structure-aware chunking:
    1. Core identity profile chunk with full metadata.
    2. Individual interaction/note chunks linked to the same contact_id.
    """
    base_meta = {
        "contact_id": contact.contact_id,
        "name": contact.name,
        "org": contact.org,
        "role": contact.role,
        "tags": ", ".join(contact.tags),
        "last_contacted": contact.last_contacted,
    }

    profile_text = (
        f"Contact: {contact.name} | Role: {contact.role} | Organization: {contact.org} | "
        f"Email: {contact.email} | Phone: {contact.phone} | Handle: {contact.handle} | "
        f"Tags: {', '.join(contact.tags)} | Last Contacted: {contact.last_contacted}"
    )

    docs = [
        Document(
            page_content=profile_text,
            metadata={
                **base_meta,
                "chunk_type": "profile",
                "chunk_id": make_chunk_id(contact.contact_id, profile_text),
            },
        )
    ]

    for note in contact.notes:
        note_text = f"[{contact.name} - {contact.org}] {note}"
        docs.append(
            Document(
                page_content=note_text,
                metadata={
                    **base_meta,
                    "chunk_type": "note",
                    "chunk_id": make_chunk_id(contact.contact_id, note_text),
                },
            )
        )

    return docs


class ContactIntelligenceSystem:
    def __init__(
        self,
        store_path: Optional[str] = None,
        chroma_dir: Optional[str] = None,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> None:
        self.store_path = store_path or os.getenv("CONTACT_STORE_PATH", "./contacts_store.json")
        self.chroma_dir = chroma_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_contacts")
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.contacts: Dict[str, Contact] = {}

        embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        reranker_model = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        model_cache_dir = os.getenv("HF_HOME") or "./.cache/huggingface"

        self.llm = ChatGoogleGenerativeAI(model=gemini_model, temperature=0)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model, cache_folder=model_cache_dir
        )
        self.reranker = CrossEncoder(reranker_model, cache_folder=model_cache_dir)

        self.vectorstore = Chroma(
            collection_name="contacts_rag",
            embedding_function=self.embeddings,
            persist_directory=self.chroma_dir,
        )
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[EnsembleRetriever] = None

        self.rewrite_chain = (
            ChatPromptTemplate.from_template(
                "Generate 3 alternative search queries to find a person in a personal contact database.\n"
                "Include variations for skills, organizations, events, and relationship context.\n"
                "Return ONLY the 3 queries, one per line, without numbering.\n\n"
                "Query: {question}"
            )
            | self.llm
            | StrOutputParser()
        )

        self.answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a personal contact and relationship assistant. Answer using ONLY the retrieved contact records. "
                    "Cite contacts using [C1], [C2] and always include their relevant contact details (email, phone, handle, or org) if present. "
                    "If no matching contact is found in the context, reply strictly with: 'No matching contact found in your records.'",
                ),
                ("human", "Contact Records:\n{context}\n\nQuestion: {question}"),
            ]
        )

        self._load_and_index()

    def _load_and_index(self) -> None:
        if os.path.exists(self.store_path):
            with open(self.store_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.contacts = {cid: Contact(**data) for cid, data in raw.items()}
        self._rebuild_indexes()

    def _save_store(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.store_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump({cid: c.model_dump() for cid, c in self.contacts.items()}, f, indent=2)

    def _rebuild_indexes(self) -> None:
        all_docs: List[Document] = []
        for contact in self.contacts.values():
            all_docs.extend(contact_to_documents(contact))

        current_ids = {d.metadata["chunk_id"] for d in all_docs}
        stale_ids = [i for i in self.vectorstore.get(include=[])["ids"] if i not in current_ids]
        if stale_ids:
            self.vectorstore.delete(ids=stale_ids)

        if not all_docs:
            self.bm25_retriever = None
            self.hybrid_retriever = None
            return

        self.vectorstore.add_documents(
            documents=all_docs,
            ids=[d.metadata["chunk_id"] for d in all_docs],
        )

        self.bm25_retriever = BM25Retriever.from_documents(all_docs)
        self.bm25_retriever.k = 15

        vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 15})
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, vector_retriever],
            weights=[self.bm25_weight, self.vector_weight],
        )

    def upsert_contact(self, contact: Contact) -> Contact:
        self.contacts[contact.contact_id] = contact
        self._save_store()
        self._rebuild_indexes()
        return contact

    def add_interaction_note(
        self, contact_id: str, note: str, touch_date: Optional[str] = None
    ) -> Contact:
        if contact_id not in self.contacts:
            raise KeyError(f"Contact '{contact_id}' not found.")
        c = self.contacts[contact_id]
        effective_date = touch_date or str(date.today())
        c.notes.append(f"({effective_date}) {note}")
        c.last_contacted = effective_date
        return self.upsert_contact(c)

    def _expand_queries(self, question: str) -> List[str]:
        raw = self.rewrite_chain.invoke({"question": question})
        variants = [
            re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", q).strip() for q in raw.splitlines() if q.strip()
        ]
        variants = [v for v in variants if v]
        seen = {question.lower()}
        queries = [question]
        for v in variants:
            if v.lower() not in seen:
                seen.add(v.lower())
                queries.append(v)
        return queries[:4]

    def search(
        self,
        question: str,
        org_filter: Optional[str] = None,
        use_multi_query: bool = True,
        use_rerank: bool = True,
        top_n: int = 5,
    ) -> List[Document]:
        if not self.hybrid_retriever:
            return []

        queries = self._expand_queries(question) if use_multi_query else [question]
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        k_smooth = 60

        for q in queries:
            hits = self.hybrid_retriever.invoke(q)
            if org_filter:
                hits = [d for d in hits if org_filter.lower() in d.metadata.get("org", "").lower()]
            for rank, doc in enumerate(hits, start=1):
                cid = doc.metadata["chunk_id"]
                doc_map[cid] = doc
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_smooth + rank))

        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        candidates = [doc_map[cid] for cid in sorted_cids[:20]]
        if not candidates:
            return []

        if use_rerank:
            scores = self.reranker.predict([(question, d.page_content) for d in candidates])
            ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
            return [doc for _, doc in ranked[:top_n]]

        return candidates[:top_n]

    def ask(self, question: str, org_filter: Optional[str] = None) -> Dict[str, Any]:
        docs = self.search(question, org_filter=org_filter)
        if not docs:
            return {"answer": "No matching contact found in your records.", "matches": []}

        context_str = "\n\n".join(
            f"[C{i}] ({d.metadata.get('name')} | {d.metadata.get('org')}) {d.page_content}"
            for i, d in enumerate(docs, start=1)
        )
        chain = self.answer_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context_str, "question": question})

        seen_contacts = set()
        matches = []
        for i, d in enumerate(docs, start=1):
            cid = d.metadata["contact_id"]
            if cid not in seen_contacts and cid in self.contacts:
                seen_contacts.add(cid)
                matches.append(
                    {
                        "citation": f"C{i}",
                        "contact": self.contacts[cid].model_dump(),
                        "matched_snippet": d.page_content,
                    }
                )

        return {"answer": answer, "matches": matches}
