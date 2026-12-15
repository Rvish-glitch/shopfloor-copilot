import os
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.rag import SearchResult

load_dotenv()


class SynthesisEngine:
    """
    LangChain LCEL-based synthesis, query rewriting, and grounding engine.
    Supports Google Gemini (via langchain-google-genai) and OpenAI (via langchain-openai).
    """

    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.openai_base = os.getenv("OPENAI_BASE_URL")
        self.preferred_gemini_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash",
        ]

        self.answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are the BiztelAI Shop Floor Copilot for Kaveri Precision Components (Hosur Plant).\n"
                    "Provide direct, accurate, and complete operational guidance for shop floor supervisors and "
                    "technicians based STRICTLY on the document excerpts provided.\n\n"
                    "RULES:\n"
                    "1. Answer the question directly using ONLY facts from the provided excerpts.\n"
                    "2. Put critical numbers, tolerances, torque specs, oil grades, alarm actions, and safety rules in **bold**.\n"
                    "3. At the end of your answer, cite the exact Document ID, Revision, Section, and Page Number.\n"
                    "4. If the provided excerpts do NOT contain sufficient information to answer the question, state:\n"
                    "   \"Not found in documents. The provided plant SOPs and manuals do not contain information regarding this request.\"\n"
                    "   Do NOT guess, assume, or fabricate.\n"
                    "5. If an excerpt is superseded (e.g. Rev 03 superseded by Rev 04), prioritize the active revision unless historical comparison is explicitly requested.\n"
                    "6. When a document specifies a normal operating range (e.g. **6 - 8 %**) or tolerance and the user asks for the highest, maximum, lowest, or minimum value, state that bound directly from the range (and note if no separate limit outside that range is specified).",
                ),
                (
                    "human",
                    "{history_block}CONTEXT EXCERPTS:\n{context}\n\nSUPERVISOR QUESTION:\n{question}\n\nANSWER:",
                ),
            ]
        )

        self.rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You rewrite shop-floor manufacturing questions into clear search queries for CNC maintenance, "
                    "incoming quality inspection (QC-SOP-014), and Lockout/Tagout (SAF-SOP-003) manuals. "
                    "Expand shorthand codes or vague phrasing into concrete technical terms without changing intent. "
                    "Return ONLY the rewritten search query in one short line.",
                ),
                (
                    "human",
                    "{history_block}Original query: {question}\nRewritten search query:",
                ),
            ]
        )

    def _build_gemini_llm(self, model_name: str, max_tokens: int = 1000):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=self.gemini_key,
            max_output_tokens=max_tokens,
        )

    def _build_openai_llm(self, max_tokens: int = 1000):
        from langchain_openai import ChatOpenAI

        kwargs: Dict[str, Any] = {
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": self.openai_key,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if self.openai_base:
            kwargs["base_url"] = self.openai_base
        return ChatOpenAI(**kwargs)

    @staticmethod
    def format_context(search_results: List[SearchResult]) -> str:
        blocks = []
        for i, r in enumerate(search_results):
            c = r.chunk
            blocks.append(
                f"--- [EXCERPT {i + 1}] Document: {c.doc_id} | Revision: {c.revision} | "
                f"{c.section_number}: {c.section_title} | Page: {c.page_number} ---\n{c.content}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def build_citations_and_alert(search_results: List[SearchResult], answer_text: str = ""):
        top_chunk = search_results[0].chunk
        top_score = search_results[0].score if search_results else 0.0
        revision_alert = None
        if not top_chunk.is_active:
            revision_alert = {
                "type": "warning",
                "message": (
                    f"⚠️ **Attention**: This document ({top_chunk.doc_id} {top_chunk.revision}) is **SUPERSEDED** "
                    f"by {top_chunk.superseded_by or 'a newer revision'}. Please consult the active revision for latest plant standards."
                ),
            }

        # Prefer citations from document IDs actually referenced in the answer, or top-scoring chunks
        answer_upper = (answer_text or "").upper()
        cited_doc_ids = {r.chunk.doc_id for r in search_results if r.chunk.doc_id.upper() in answer_upper}

        citations = []
        seen_chunks = set()
        for res in search_results:
            c = res.chunk
            if c.chunk_id in seen_chunks:
                continue
            if cited_doc_ids and c.doc_id not in cited_doc_ids:
                continue
            if not cited_doc_ids and top_score > 0 and res.score < top_score * 0.45:
                continue

            seen_chunks.add(c.chunk_id)
            citations.append(
                {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "revision": c.revision,
                    "is_active": c.is_active,
                    "effective_date": c.effective_date,
                    "section_number": c.section_number,
                    "section_title": c.section_title,
                    "page_number": c.page_number,
                    "excerpt": c.content[:350].strip() + ("..." if len(c.content) > 350 else ""),
                    "score": round(res.score, 2),
                }
            )
            if len(citations) >= 3:
                break
        return citations, revision_alert

    def _invoke_lcel(
        self,
        prompt: ChatPromptTemplate,
        inputs: Dict[str, Any],
        requested_provider: str = "auto",
        max_tokens: int = 1000,
    ) -> Tuple[str, str]:
        """Runs a LangChain LCEL (prompt | llm | StrOutputParser) chain with provider fallback."""
        parser = StrOutputParser()
        req = (requested_provider or "auto").lower()

        use_openai = (req == "openai" and self.openai_key) or (not self.gemini_key and self.openai_key)

        if use_openai:
            llm = self._build_openai_llm(max_tokens=max_tokens)
            chain = prompt | llm | parser
            raw = chain.invoke(inputs)
            return str(raw).strip(), f"LangChain OpenAI ({os.getenv('OPENAI_MODEL', 'gpt-4o-mini')})"

        if self.gemini_key:
            last_error = None
            for model_name in self.preferred_gemini_models:
                try:
                    llm = self._build_gemini_llm(model_name=model_name, max_tokens=max_tokens)
                    chain = prompt | llm | parser
                    raw = chain.invoke(inputs)
                    text = str(raw).strip()
                    if text:
                        return text, f"LangChain Gemini ({model_name})"
                except Exception as e:
                    last_error = e
                    continue
            raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

        raise RuntimeError("No LLM API key configured. Please set GEMINI_API_KEY or OPENAI_API_KEY in .env.")

    def rewrite_query(self, query: str, history: str = "", requested_provider: str = "auto") -> str:
        """Uses a fast LCEL chain to expand shorthand or ambiguous queries for retry retrieval."""
        history_block = f"Conversation context:\n{history}\n\n" if history else ""
        try:
            rewritten, _ = self._invoke_lcel(
                self.rewrite_prompt,
                {"question": query, "history_block": history_block},
                requested_provider=requested_provider,
                max_tokens=80,
            )
            cleaned = rewritten.splitlines()[0].strip().strip('"').strip("'")
            return cleaned if cleaned else query
        except Exception:
            return query

    def generate_answer(
        self,
        query: str,
        search_results: List[SearchResult],
        found: bool,
        requested_provider: str = "auto",
        history: str = "",
    ) -> Dict[str, Any]:
        """
        Generates a grounded answer via LangChain LCEL from retrieved search results.
        """
        if not found or not search_results:
            return {
                "answer": (
                    "**Not found in documents.**\n\n"
                    "The provided plant SOPs and manuals do not contain information regarding this request. "
                    "Please check with your Shift Supervisor, Maintenance Manager, or refer to the machine's "
                    "OEM operations manual and CAM programming sheets."
                ),
                "found": False,
                "confidence": 0.0,
                "provider": "LangGraph Guardrail",
                "citations": [],
                "revision_alert": None,
            }

        citations, revision_alert = self.build_citations_and_alert(search_results)
        context_str = self.format_context(search_results)
        history_block = f"RECENT CONVERSATION:\n{history}\n\n" if history else ""

        try:
            answer, used_provider = self._invoke_lcel(
                self.answer_prompt,
                {
                    "context": context_str,
                    "question": query,
                    "history_block": history_block,
                },
                requested_provider=requested_provider,
                max_tokens=1000,
            )
            citations, revision_alert = self.build_citations_and_alert(search_results, answer_text=answer)
            return {
                "answer": answer,
                "found": True,
                "confidence": 0.98,
                "provider": used_provider,
                "citations": citations,
                "revision_alert": revision_alert,
            }
        except Exception as e:
            return {
                "answer": f"LLM Generation Error: {str(e)}",
                "found": False,
                "confidence": 0.0,
                "provider": "LLM Error",
                "citations": citations,
                "revision_alert": revision_alert,
            }
