from __future__ import annotations

import json
import math
import os
import re
from io import BytesIO
from typing import List, Optional, Dict, Tuple, Any
from sqlalchemy.orm import Session, joinedload

import chromadb
from database.models import Document, DocumentChunk
from database.connection import get_db_session, init_db
from schemas.blog import EvidenceItem

# Ensure DB tables exist & migrate columns
init_db()

# Initialize ChromaDB persistent vector store client
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
chroma_collection = chroma_client.get_or_create_collection(
    name="rag_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [t for t in tokens if len(t) > 2]

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extracts raw plain text from PDF file bytes using pypdf and cleans icon glyphs / font ligatures."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(pdf_bytes))
        extracted_pages = []
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text()
            if txt and txt.strip():
                # Clean PDF font icon ligatures (FontAwesome symbols) so fields are cleanly separated
                cleaned_txt = txt.strip()
                cleaned_txt = re.sub(r"[✉✉️]", " Email: ", cleaned_txt)
                cleaned_txt = re.sub(r"♂phone-alt|📱|📞|☎️", " Phone: ", cleaned_txt)
                cleaned_txt = re.sub(r"/linkedin-in|LinkedIn:", " LinkedIn: ", cleaned_txt)
                cleaned_txt = re.sub(r"/github|GitHub:", " GitHub: ", cleaned_txt)
                extracted_pages.append(f"--- Page {idx + 1} ---\n{cleaned_txt}")
        return "\n\n".join(extracted_pages).strip()
    except Exception as e:
        return f"[PDF Parsing Error: {str(e)}]"

class RAGService:
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 150) -> List[str]:
        """Splits text into 1200-character chunks with 150-character overlap for optimal LLM context & speed."""
        text = text.strip()
        if not text:
            return []
        
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += (chunk_size - chunk_overlap)
        return chunks

    @classmethod
    def ingest_document(cls, filename: str, content: str | bytes, user_id: Optional[str] = None, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """Stores a document (PDF bytes or text) with conversation_id & user_id scoping, SQLite chunk records, and ChromaDB vector embeddings."""
        db: Session = get_db_session()
        try:
            effective_user_id = user_id or "default_user"
            effective_conv_id = conversation_id or "default_conv"
            
            # Skip duplicate re-ingestion if document filename already exists for this conversation in SQLite
            query_filter = [Document.filename == filename]
            if conversation_id:
                query_filter.append(Document.conversation_id == conversation_id)
            elif user_id:
                query_filter.append(Document.user_id == user_id)

            existing = db.query(Document).options(joinedload(Document.chunks)).filter(*query_filter).first()
            if existing and len(existing.chunks) > 0 and len(existing.content) > 100:
                return {
                    "id": existing.id,
                    "filename": existing.filename,
                    "created_at": existing.created_at,
                    "chunk_count": len(existing.chunks),
                }

            if isinstance(content, bytes) or filename.lower().endswith(".pdf"):
                if isinstance(content, str):
                    content = content.encode("utf-8", errors="ignore")
                text_content = extract_text_from_pdf_bytes(content)
            else:
                text_content = str(content)

            doc = Document(filename=filename, content=text_content, user_id=effective_user_id, conversation_id=effective_conv_id)
            db.add(doc)
            db.flush()

            chunks = cls.chunk_text(text_content)
            chunk_objects = []
            chroma_ids = []
            chroma_documents = []
            chroma_metadatas = []

            for idx, chunk_text in enumerate(chunks):
                chunk_id = f"{doc.id}_chunk_{idx}"
                chunk_objects.append(
                    DocumentChunk(
                        id=chunk_id,
                        document_id=doc.id,
                        chunk_index=idx,
                        content=chunk_text,
                        metadata_json=json.dumps({
                            "filename": filename,
                            "chunk_index": idx,
                            "user_id": effective_user_id,
                            "conversation_id": effective_conv_id
                        }),
                    )
                )
                chroma_ids.append(chunk_id)
                chroma_documents.append(chunk_text)
                chroma_metadatas.append({
                    "filename": filename,
                    "chunk_index": idx,
                    "document_id": doc.id,
                    "user_id": effective_user_id,
                    "conversation_id": effective_conv_id,
                })

            db.add_all(chunk_objects)
            db.commit()

            # Store dense vectors in ChromaDB persistent collection
            if chroma_ids:
                try:
                    chroma_collection.add(
                        ids=chroma_ids,
                        documents=chroma_documents,
                        metadatas=chroma_metadatas
                    )
                except Exception as ce:
                    print(f"ChromaDB insert warning: {ce}")

            return {
                "id": doc.id,
                "filename": doc.filename,
                "created_at": doc.created_at,
                "chunk_count": len(chunks),
            }
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def list_documents(user_id: Optional[str] = None, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        db: Session = get_db_session()
        try:
            query = db.query(Document).options(joinedload(Document.chunks))
            if conversation_id:
                query = query.filter(Document.conversation_id == conversation_id)
            elif user_id:
                query = query.filter(Document.user_id == user_id)

            docs = query.order_by(Document.created_at.desc()).all()
            
            result = []
            for d in docs:
                result.append({
                    "id": d.id,
                    "filename": d.filename,
                    "content": d.content,
                    "created_at": d.created_at,
                    "chunk_count": len(d.chunks),
                })
            return result
        finally:
            db.close()

    @staticmethod
    def delete_document(document_id: str):
        db: Session = get_db_session()
        try:
            doc = db.query(Document).options(joinedload(Document.chunks)).filter(Document.id == document_id).first()
            if doc:
                chunk_ids = [c.id for c in doc.chunks]
                if chunk_ids:
                    try:
                        chroma_collection.delete(ids=chunk_ids)
                    except Exception:
                        pass
                db.delete(doc)
                db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @classmethod
    def query_knowledge_base(cls, query: str, user_id: Optional[str] = None, conversation_id: Optional[str] = None, top_k: int = 4) -> List[EvidenceItem]:
        """
        Hybrid Vector RAG Search using ChromaDB Dense Similarity + SQLite TF-IDF Sparse Keyword Ranking,
        re-ranked via Reciprocal Rank Fusion (RRF) with strict conversation_id / user_id scoping.
        """
        effective_user_id = user_id or "default_user"
        effective_conv_id = conversation_id
        
        where_filter: Dict[str, Any] = {}
        if effective_conv_id:
            where_filter = {"conversation_id": effective_conv_id}
        elif effective_user_id:
            where_filter = {"user_id": effective_user_id}

        # --- 1. Dense Vector Search (ChromaDB) ---
        vector_ranks: Dict[str, Tuple[int, str, str, int]] = {}  # chunk_id -> (rank, content, filename, chunk_index)
        try:
            v_results = chroma_collection.query(
                query_texts=[query],
                n_results=top_k * 3,
                where=where_filter if where_filter else None
            )
            if v_results and v_results.get("ids") and v_results["ids"][0]:
                for rank, (cid, doc_txt, meta) in enumerate(zip(
                    v_results["ids"][0],
                    v_results["documents"][0],
                    v_results["metadatas"][0]
                ), start=1):
                    vector_ranks[cid] = (rank, doc_txt, meta.get("filename", "doc"), meta.get("chunk_index", 0))
        except Exception as ve:
            print(f"ChromaDB query fallback: {ve}")

        # --- 2. Sparse Keyword Search (TF-IDF over SQLite) ---
        db: Session = get_db_session()
        tfidf_ranks: Dict[str, Tuple[int, str, str, int]] = {}
        try:
            q_builder = db.query(DocumentChunk).options(joinedload(DocumentChunk.document)).join(DocumentChunk.document)
            if effective_conv_id:
                q_builder = q_builder.filter(Document.conversation_id == effective_conv_id)
            elif effective_user_id:
                q_builder = q_builder.filter(Document.user_id == effective_user_id)

            chunks = q_builder.all()
            query_tokens = set(_tokenize(query))

            if chunks and query_tokens:
                scored_chunks = []
                for chunk in chunks:
                    chunk_tokens = _tokenize(chunk.content)
                    if not chunk_tokens:
                        continue
                    matches = sum(1 for token in chunk_tokens if token in query_tokens)
                    if matches > 0:
                        score = matches / (math.log(len(chunk_tokens) + 1.0) + 1.0)
                        doc_fn = chunk.document.filename if chunk.document else "document"
                        scored_chunks.append((score, chunk, doc_fn))

                scored_chunks.sort(key=lambda x: x[0], reverse=True)
                for rank, (score, chunk, fn) in enumerate(scored_chunks[:top_k * 3], start=1):
                    tfidf_ranks[chunk.id] = (rank, chunk.content, fn, chunk.chunk_index)
        finally:
            db.close()

        # --- 3. Reciprocal Rank Fusion (RRF) ---
        rrf_scores: Dict[str, Dict[str, Any]] = {}
        c_k = 60.0  # RRF constant

        all_chunk_ids = set(vector_ranks.keys()).union(set(tfidf_ranks.keys()))
        if not all_chunk_ids:
            return []

        for cid in all_chunk_ids:
            score = 0.0
            content = ""
            filename = "document"
            chunk_idx = 0

            if cid in vector_ranks:
                vrank, content, filename, chunk_idx = vector_ranks[cid]
                score += 1.0 / (c_k + vrank)

            if cid in tfidf_ranks:
                trank, tcontent, tfilename, tchunk_idx = tfidf_ranks[cid]
                content = content or tcontent
                filename = filename or tfilename
                chunk_idx = chunk_idx or tchunk_idx
                score += 1.0 / (c_k + trank)

            rrf_scores[cid] = {
                "score": score,
                "content": content,
                "filename": filename,
                "chunk_index": chunk_idx,
            }

        sorted_rrf = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)

        evidence_items: List[EvidenceItem] = []
        for item in sorted_rrf[:top_k]:
            evidence_items.append(
                EvidenceItem(
                    title=f"[Local Doc] {item['filename']} (Chunk #{item['chunk_index'] + 1})",
                    url=f"file://knowledge_base/{item['filename']}#chunk-{item['chunk_index']}",
                    snippet=item["content"][:1200],  # Full chunk length snippet (1200 chars)
                    source="local_knowledge_base",
                )
            )

        return evidence_items
