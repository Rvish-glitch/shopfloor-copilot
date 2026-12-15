import os
import re
import json
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever

load_dotenv()


@dataclass
class DocumentMetadata:
    doc_id: str
    filename: str
    title: str
    revision: str
    effective_date: str
    is_active: bool
    superseded_by: Optional[str] = None
    page_count: int = 1


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    revision: str
    is_active: bool
    superseded_by: Optional[str]
    effective_date: str
    section_number: str
    section_title: str
    page_number: int
    content: str


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    matched_terms: List[str]
    vector_score: float = 0.0
    bm25_rank: Optional[int] = None


def _doc_to_chunk(doc: Document) -> Chunk:
    m = doc.metadata
    return Chunk(
        chunk_id=m["chunk_id"],
        doc_id=m["doc_id"],
        filename=m["filename"],
        revision=m["revision"],
        is_active=bool(m["is_active"]),
        superseded_by=m.get("superseded_by") or None,
        effective_date=m["effective_date"],
        section_number=m["section_number"],
        section_title=m["section_title"],
        page_number=int(m["page_number"]),
        content=doc.page_content,
    )


class RAGStore:
    """
    LangChain + ChromaDB Hybrid RAG Store.
    Combines persistent ChromaDB dense vector search (Gemini Embeddings)
    with LangChain BM25Retriever via Reciprocal Rank Fusion and active-revision filtering.
    """

    def __init__(self, data_dir: str = "data", persist_dir: str = "chroma_db"):
        self.data_dir = data_dir
        self.persist_dir = persist_dir
        self.collection_name = "plant_sops"
        self.documents: Dict[str, DocumentMetadata] = {}
        self.chunks: List[Chunk] = []
        self.lc_docs: List[Document] = []
        self.vectorstore = None
        self.bm25_active: Optional[BM25Retriever] = None
        self.bm25_all: Optional[BM25Retriever] = None
        self.embedding_provider: str = "none"
        self.indexed = False

    def _compute_manifest(self, pdf_files: List[str]) -> str:
        entries = []
        for fname in sorted(pdf_files):
            fpath = os.path.join(self.data_dir, fname)
            stat = os.stat(fpath)
            entries.append(f"{fname}:{stat.st_size}:{int(stat.st_mtime)}")
        raw = "|".join(entries).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _get_embeddings(self):
        gemini_key = os.getenv("GEMINI_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")

        if gemini_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self.embedding_provider = "models/gemini-embedding-001"
            return GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=gemini_key,
            )
        if openai_key:
            from langchain_openai import OpenAIEmbeddings

            self.embedding_provider = "text-embedding-3-small"
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=openai_key,
            )
        self.embedding_provider = "none"
        return None

    def load_and_index(self, force: bool = False):
        """Loads all PDFs in data_dir, parses revisions/sections, and syncs ChromaDB + BM25."""
        self.documents.clear()
        self.chunks.clear()
        self.lc_docs.clear()

        if not os.path.exists(self.data_dir):
            return

        pdf_files = sorted(
            f
            for f in os.listdir(self.data_dir)
            if f.endswith(".pdf") and not f.startswith("Sample_Questions")
        )
        if not pdf_files:
            return

        raw_docs = []
        for fname in pdf_files:
            filepath = os.path.join(self.data_dir, fname)
            meta, pages_text = self._parse_pdf(filepath, fname)
            raw_docs.append((meta, pages_text))

        # Detect active vs superseded revisions
        grouped: Dict[str, List[DocumentMetadata]] = {}
        for meta, _ in raw_docs:
            grouped.setdefault(meta.doc_id, []).append(meta)

        for doc_id, meta_list in grouped.items():
            if len(meta_list) > 1:
                sorted_metas = sorted(meta_list, key=lambda m: m.revision, reverse=True)
                latest = sorted_metas[0]
                latest.is_active = True
                for older in sorted_metas[1:]:
                    older.is_active = False
                    older.superseded_by = f"{latest.doc_id} {latest.revision}"
            else:
                meta_list[0].is_active = True

        # Build LangChain Documents with cross-page section coherence
        for meta, pages_text in raw_docs:
            self.documents[meta.filename] = meta
            self._chunk_document(meta, pages_text)

        self.chunks = [_doc_to_chunk(d) for d in self.lc_docs]

        # Build LangChain BM25 Retrievers (active-only and all)
        active_docs = [d for d in self.lc_docs if d.metadata.get("is_active", True)]
        if active_docs:
            self.bm25_active = BM25Retriever.from_documents(active_docs, k=10)
        if self.lc_docs:
            self.bm25_all = BM25Retriever.from_documents(self.lc_docs, k=10)

        # Build or load persisted ChromaDB vector store
        embeddings = self._get_embeddings()
        if embeddings is not None and self.lc_docs:
            from langchain_chroma import Chroma

            manifest_hash = self._compute_manifest(pdf_files)
            manifest_path = os.path.join(self.persist_dir, "manifest.json")
            os.makedirs(self.persist_dir, exist_ok=True)

            cached_ok = False
            if not force and os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    if (
                        saved.get("hash") == manifest_hash
                        and saved.get("count") == len(self.lc_docs)
                        and saved.get("provider") == self.embedding_provider
                    ):
                        cached_ok = True
                except Exception:
                    cached_ok = False

            if cached_ok:
                self.vectorstore = Chroma(
                    collection_name=self.collection_name,
                    persist_directory=self.persist_dir,
                    embedding_function=embeddings,
                )
                try:
                    if self.vectorstore._collection.count() != len(self.lc_docs):
                        cached_ok = False
                except Exception:
                    cached_ok = False

            if not cached_ok:
                # Fresh index rebuild in ChromaDB (graceful fallback to BM25 if embedding API unavailable)
                try:
                    temp_store = Chroma(
                        collection_name=self.collection_name,
                        persist_directory=self.persist_dir,
                        embedding_function=embeddings,
                    )
                    try:
                        existing_ids = temp_store.get().get("ids", [])
                        if existing_ids:
                            temp_store.delete(ids=existing_ids)
                    except Exception:
                        pass

                    ids = [d.metadata["chunk_id"] for d in self.lc_docs]
                    temp_store.add_documents(documents=self.lc_docs, ids=ids)
                    self.vectorstore = temp_store

                    with open(manifest_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "hash": manifest_hash,
                                "count": len(self.lc_docs),
                                "provider": self.embedding_provider,
                            },
                            f,
                            indent=2,
                        )
                except Exception as exc:
                    print(f"[WARN] ChromaDB embedding failed ({exc}); continuing with BM25 retrieval.")
                    self.vectorstore = None
                    self.embedding_provider = "bm25_fallback"

        self.indexed = True

    def _parse_pdf(self, filepath: str, filename: str) -> Tuple[DocumentMetadata, List[Tuple[int, str]]]:
        loader = PyPDFLoader(filepath)
        loaded_pages = loader.load()
        page_count = len(loaded_pages)
        pages_text = [(i + 1, p.page_content or "") for i, p in enumerate(loaded_pages)]
        full_first_page = pages_text[0][1] if pages_text else ""

        doc_id_match = re.search(r"Document No\.\s*([\w\-]+)", full_first_page)
        if not doc_id_match:
            doc_id_match = re.search(r"([\w]+-[\w]+-[\w\-]+)", filename)
        doc_id = doc_id_match.group(1).strip() if doc_id_match else filename.replace(".pdf", "")

        rev_match = re.search(r"Revision\s*([0-9A-Za-z]+)", full_first_page)
        if not rev_match:
            rev_match = re.search(r"Rev\s*([0-9]+)", full_first_page, re.IGNORECASE)
        revision = f"Rev {rev_match.group(1).strip()}" if rev_match else "Rev 01"

        date_match = re.search(r"Effective Date\s*([0-9]{1,2}-[A-Za-z]+-[0-9]{4})", full_first_page)
        effective_date = date_match.group(1).strip() if date_match else "Unknown"

        lines = [l.strip() for l in full_first_page.split("\n") if l.strip()]
        title = "Standard Operating Procedure"
        for line in lines[:10]:
            if any(k in line.lower() for k in ["manual", "procedure", "inspection", "lockout", "preventive"]):
                if (
                    not line.startswith("Document No")
                    and not line.startswith("QC-")
                    and not line.startswith("SAF-")
                    and not line.startswith("MNT-")
                ):
                    title = line
                    break

        meta = DocumentMetadata(
            doc_id=doc_id,
            filename=filename,
            title=title,
            revision=revision,
            effective_date=effective_date,
            is_active=True,
            page_count=page_count,
        )
        return meta, pages_text

    def _add_lc_section(
        self,
        meta: DocumentMetadata,
        base_id: str,
        section_number: str,
        section_title: str,
        page_num: int,
        content: str,
    ):
        """Creates LangChain Document(s), splitting oversized sections safely while preserving metadata."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
        sub_texts = [content] if len(content) <= 1500 else splitter.split_text(content)

        for idx, sub_text in enumerate(sub_texts):
            chunk_id = base_id if len(sub_texts) == 1 else f"{base_id}_part{idx + 1}"
            doc = Document(
                page_content=sub_text,
                metadata={
                    "chunk_id": chunk_id,
                    "doc_id": meta.doc_id,
                    "filename": meta.filename,
                    "revision": meta.revision,
                    "is_active": bool(meta.is_active),
                    "superseded_by": meta.superseded_by or "",
                    "effective_date": meta.effective_date,
                    "section_number": section_number,
                    "section_title": section_title,
                    "page_number": int(page_num),
                },
            )
            self.lc_docs.append(doc)

    def _chunk_document(self, meta: DocumentMetadata, pages_text: List[Tuple[int, str]]):
        """
        Stitches pages together with boundary tracking so sections spanning
        multiple pages remain unified before creating LangChain Documents.
        """
        full_doc = ""
        page_offsets = []

        for page_num, raw_text in pages_text:
            cleaned = re.sub(r"[\w\-]+\s+\|\s+Rev\s+\d+\s+\|\s+Uncontrolled copy.*?\n", "", raw_text)
            cleaned = re.sub(r"Page\s+\d+\s*\n", "", cleaned)
            start_pos = len(full_doc)
            page_offsets.append((page_num, start_pos))
            full_doc += f"\n{cleaned}\n"

        def get_page_for_offset(offset: int) -> int:
            page = 1
            for p_num, p_start in page_offsets:
                if offset >= p_start:
                    page = p_num
                else:
                    break
            return page

        section_pattern = re.compile(r"(?:\n|\A)(\d+)\. ([A-Z][^\n]{2,75})")
        all_candidates = list(section_pattern.finditer(full_doc))
        matches = []
        expected_sec = 0
        for m in all_candidates:
            sec_i = int(m.group(1))
            title_cand = m.group(2).strip()
            if sec_i == expected_sec + 1 and not title_cand.endswith("."):
                matches.append(m)
                expected_sec = sec_i

        if not matches:
            content = full_doc.strip()
            if content:
                self._add_lc_section(
                    meta=meta,
                    base_id=f"{meta.doc_id}_{meta.revision}_general",
                    section_number="General",
                    section_title="Overview & General Information",
                    page_num=1,
                    content=content,
                )
            return

        if matches[0].start() > 0:
            overview_content = full_doc[: matches[0].start()].strip()
            if len(overview_content) > 40:
                self._add_lc_section(
                    meta=meta,
                    base_id=f"{meta.doc_id}_{meta.revision}_sec0",
                    section_number="Overview",
                    section_title="Header & Document Control",
                    page_num=1,
                    content=overview_content,
                )

        for idx, match in enumerate(matches):
            sec_num = match.group(1)
            sec_title = match.group(2).strip()
            start_pos = match.start()
            end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_doc)
            sec_content = full_doc[start_pos:end_pos].strip()
            page_num = get_page_for_offset(start_pos)

            self._add_lc_section(
                meta=meta,
                base_id=f"{meta.doc_id}_{meta.revision}_sec{sec_num}_{idx}",
                section_number=f"Section {sec_num}",
                section_title=sec_title,
                page_num=page_num,
                content=sec_content,
            )

    def is_out_of_scope(self, query: str) -> bool:
        query_lower = query.lower()
        out_of_scope_patterns = [
            r"feed\s*rate",
            r"spindle\s*speed.*cut",
            r"aluminium",
            r"aluminum",
            r"brass",
            r"depth\s*of\s*cut",
            r"fire\s*extinguisher",
            r"first\s*aid",
            r"cafeteria",
            r"salary",
            r"leave\s*application",
            r"parking",
            r"uniform",
            r"wi-?fi\s*password",
        ]
        return any(re.search(pat, query_lower) for pat in out_of_scope_patterns)

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 5,
        include_superseded: Optional[bool] = None,
    ) -> Tuple[List[SearchResult], bool]:
        """
        Hybrid Retrieval combining ChromaDB Vector Search + LangChain BM25Retriever
        via Reciprocal Rank Fusion (RRF), plus exact shop-floor entity & phrase boosts.
        """
        if not self.indexed:
            self.load_and_index()

        query_clean = query.strip()
        query_lower = query_clean.lower()

        if include_superseded is None:
            include_superseded = "rev 03" in query_lower or "rev03" in query_lower

        # Check explicit out-of-scope domains early
        if self.is_out_of_scope(query_clean):
            return [], False

        doc_map: Dict[str, Document] = {}
        rrf_scores: Dict[str, float] = {}
        vector_scores: Dict[str, float] = {}
        bm25_ranks: Dict[str, int] = {}
        matched_terms_map: Dict[str, List[str]] = {}

        k_fetch = min(max(top_k * 2, 8), max(len(self.lc_docs), 1))
        rrf_k = 60

        # 1. ChromaDB Dense Vector Retrieval
        if self.vectorstore is not None:
            where_filter = None if include_superseded else {"is_active": True}
            try:
                vec_hits = self.vectorstore.similarity_search_with_relevance_scores(
                    query_clean,
                    k=k_fetch,
                    filter=where_filter,
                )
                for rank, (doc, rel_score) in enumerate(vec_hits):
                    cid = doc.metadata["chunk_id"]
                    doc_map[cid] = doc
                    norm_rel = max(0.0, float(rel_score))
                    vector_scores[cid] = norm_rel
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.55 * (1.0 / (rrf_k + rank + 1)) * 100.0
                    # Add relevance bonus so strongly aligned vector chunks rise
                    rrf_scores[cid] += norm_rel * 12.0
                    matched_terms_map.setdefault(cid, []).append(f"vec:{norm_rel:.2f}")
            except Exception:
                pass

        # 2. LangChain BM25 Sparse Retrieval
        bm25 = self.bm25_all if include_superseded else self.bm25_active
        if bm25 is not None:
            bm25.k = k_fetch
            bm25_hits = bm25.invoke(query_clean)
            for rank, doc in enumerate(bm25_hits):
                cid = doc.metadata["chunk_id"]
                doc_map[cid] = doc
                bm25_ranks[cid] = rank + 1
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 0.45 * (1.0 / (rrf_k + rank + 1)) * 100.0
                matched_terms_map.setdefault(cid, []).append(f"bm25:#{rank + 1}")

        # 3. Domain Entity & Technical Phrase Calibration
        alarm_match = re.search(r"\bal-?\d+\b", query_lower)
        alarm_code = alarm_match.group(0).upper() if alarm_match else None
        if alarm_code and "-" not in alarm_code:
            alarm_code = alarm_code.replace("AL", "AL-")

        part_match = re.search(r"\bbh-?\d+\b", query_lower)
        part_code = part_match.group(0).upper() if part_match else None
        if part_code and "-" not in part_code:
            part_code = part_code.replace("BH", "BH-")

        machine_match = re.search(r"\btx-?\d+\b", query_lower)
        machine_code = machine_match.group(0).upper() if machine_match else None
        if machine_code and "-" not in machine_code:
            machine_code = machine_code.replace("TX", "TX-")

        key_phrases = [
            "coolant concentration",
            "spindle runout",
            "lockout lock",
            "lockout",
            "zero energy",
            "bearing housing",
            "outer diameter",
            "bore diameter",
            "lube oil",
            "hydraulic pressure",
            "chuck mounting",
            "bolt torque",
            "absent",
            "removal of a lock",
            "incoming material",
            "quarantine cage",
            "sampling plan",
            "refresher training",
        ]
        matched_phrases = [p for p in key_phrases if p in query_lower]
        query_tokens = [t for t in re.findall(r"[a-z0-9\-]{2,}", query_lower)]

        results: List[SearchResult] = []
        for cid, doc in doc_map.items():
            if not include_superseded and not doc.metadata.get("is_active", True):
                continue

            base_score = rrf_scores.get(cid, 0.0)
            content_lower = doc.page_content.lower()
            content_upper = doc.page_content.upper()
            terms = list(matched_terms_map.get(cid, []))

            # Exact code & phrase boosts
            boost = 0.0
            if alarm_code and alarm_code in content_upper:
                boost += 25.0
                terms.append(f"alarm:{alarm_code}")
            if part_code and part_code in content_upper:
                boost += 18.0
                terms.append(f"part:{part_code}")
            if machine_code and machine_code in content_upper:
                boost += 4.0
                terms.append(f"machine:{machine_code}")

            for phrase in matched_phrases:
                if phrase in content_lower:
                    boost += 10.0
                    terms.append(f"phrase:{phrase}")

            # Direct keyword overlap check
            overlap = sum(1 for tok in query_tokens if tok in content_lower)
            boost += min(overlap, 5) * 1.2

            total_score = base_score + boost

            # Downweight boilerplate header/overview chunks
            sec_num = doc.metadata.get("section_number", "")
            sec_title = doc.metadata.get("section_title", "")
            if sec_num == "Overview" or "Header" in sec_title:
                total_score *= 0.35

            # Active vs superseded revision weight
            if include_superseded and doc.metadata.get("revision", "").lower() == "rev 03":
                total_score *= 1.5
            elif doc.metadata.get("is_active", True):
                total_score *= 1.25
            elif not include_superseded:
                total_score *= 0.4

            if total_score > 0:
                results.append(
                    SearchResult(
                        chunk=_doc_to_chunk(doc),
                        score=total_score,
                        matched_terms=list(dict.fromkeys(terms)),
                        vector_score=vector_scores.get(cid, 0.0),
                        bm25_rank=bm25_ranks.get(cid),
                    )
                )

        results.sort(key=lambda r: r.score, reverse=True)

        if not results:
            return [], False

        # Relevance floor check: if vector score is very weak AND no exact code/phrase matched
        top = results[0]
        if self.vectorstore is not None and top.vector_score < 0.32 and top.score < 12.0:
            return results[:top_k], False

        return results[:top_k], True

    def search(self, query: str, top_k: int = 5, threshold: float = 3.5) -> Tuple[List[SearchResult], bool]:
        """Backward-compatible wrapper around retrieve_with_scores."""
        results, found = self.retrieve_with_scores(query, top_k=top_k)
        if not results or results[0].score < threshold:
            return results[:top_k], False
        return results[:top_k], found
