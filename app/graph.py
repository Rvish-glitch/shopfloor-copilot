import re
from typing import TypedDict, Annotated, List, Dict, Any, Optional

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from app.rag import RAGStore, Chunk, SearchResult
from app.llm import SynthesisEngine


def _serialize_results(results: List[SearchResult]) -> List[Dict[str, Any]]:
    return [
        {
            "score": r.score,
            "matched_terms": r.matched_terms,
            "vector_score": r.vector_score,
            "bm25_rank": r.bm25_rank,
            "chunk": {
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "filename": r.chunk.filename,
                "revision": r.chunk.revision,
                "is_active": r.chunk.is_active,
                "superseded_by": r.chunk.superseded_by,
                "effective_date": r.chunk.effective_date,
                "section_number": r.chunk.section_number,
                "section_title": r.chunk.section_title,
                "page_number": r.chunk.page_number,
                "content": r.chunk.content,
            },
        }
        for r in results
    ]


def _deserialize_results(items: List[Dict[str, Any]]) -> List[SearchResult]:
    out = []
    for item in items:
        c = item["chunk"]
        out.append(
            SearchResult(
                chunk=Chunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    filename=c["filename"],
                    revision=c["revision"],
                    is_active=c["is_active"],
                    superseded_by=c.get("superseded_by"),
                    effective_date=c["effective_date"],
                    section_number=c["section_number"],
                    section_title=c["section_title"],
                    page_number=c["page_number"],
                    content=c["content"],
                ),
                score=item["score"],
                matched_terms=item.get("matched_terms", []),
                vector_score=item.get("vector_score", 0.0),
                bm25_rank=item.get("bm25_rank"),
            )
        )
    return out


class AgentState(TypedDict):
    question: str
    normalized_query: str
    rewritten_query: Optional[str]
    provider: str
    include_superseded: bool
    retry_count: int
    search_results: List[Dict[str, Any]]
    top_vector_score: float
    top_hybrid_score: float
    grade: str  # "relevant" | "ambiguous" | "irrelevant"
    answer: str
    found: bool
    grounded: bool
    confidence: float
    used_provider: str
    citations: List[Dict[str, Any]]
    revision_alert: Optional[Dict[str, Any]]
    graph_path: List[str]
    messages: Annotated[List[Any], add_messages]


REFUSAL_MESSAGE = (
    "**Not found in documents.**\n\n"
    "The provided plant SOPs and manuals do not contain information regarding this request. "
    "Please check with your Shift Supervisor, Maintenance Manager, or refer to the machine's "
    "OEM operations manual and CAM programming sheets."
)


class ShopFloorCopilotGraph:
    """
    Stateful Corrective RAG orchestrator built with LangGraph.
    Graph flow:
      normalize_and_route -> hybrid_retrieve -> grade_documents
        ├─ relevant -> generate_answer -> verify_grounding -> END (or refuse_out_of_scope)
        ├─ ambiguous (retry_count < 1) -> rewrite_query -> hybrid_retrieve
        └─ irrelevant -> refuse_out_of_scope -> END
    """

    def __init__(self, rag_store: RAGStore, llm_engine: SynthesisEngine):
        self.rag_store = rag_store
        self.llm_engine = llm_engine
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("normalize_and_route", self._normalize_and_route)
        builder.add_node("hybrid_retrieve", self._hybrid_retrieve)
        builder.add_node("grade_documents", self._grade_documents)
        builder.add_node("rewrite_query", self._rewrite_query)
        builder.add_node("generate_answer", self._generate_answer)
        builder.add_node("verify_grounding", self._verify_grounding)
        builder.add_node("refuse_out_of_scope", self._refuse_out_of_scope)

        builder.add_edge(START, "normalize_and_route")

        builder.add_conditional_edges(
            "normalize_and_route",
            self._route_after_normalize,
            {
                "retrieve": "hybrid_retrieve",
                "refuse": "refuse_out_of_scope",
            },
        )

        builder.add_edge("hybrid_retrieve", "grade_documents")

        builder.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {
                "generate": "generate_answer",
                "rewrite": "rewrite_query",
                "refuse": "refuse_out_of_scope",
            },
        )

        builder.add_edge("rewrite_query", "hybrid_retrieve")
        builder.add_edge("generate_answer", "verify_grounding")

        builder.add_conditional_edges(
            "verify_grounding",
            self._route_after_verify,
            {
                "done": END,
                "refuse": "refuse_out_of_scope",
            },
        )

        builder.add_edge("refuse_out_of_scope", END)

        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _format_recent_history(messages: List[Any], max_turns: int = 2) -> str:
        # Exclude the current trailing HumanMessage
        prior = messages[:-1] if messages else []
        if not prior:
            return ""
        tail = prior[-(max_turns * 2) :]
        lines = []
        for msg in tail:
            role = "Supervisor" if isinstance(msg, HumanMessage) else "Copilot"
            content = str(getattr(msg, "content", "")).strip()
            if content:
                lines.append(f"{role}: {content[:240]}")
        return "\n".join(lines)

    def _normalize_and_route(self, state: AgentState) -> Dict[str, Any]:
        q = state["question"].strip()

        # Normalize common shop-floor shorthand codes (e.g. AL104 -> AL-104, BH220 -> BH-220, TX200 -> TX-200)
        normalized = re.sub(r"\b(AL|BH|TX)(\d+)\b", r"\1-\2", q, flags=re.IGNORECASE)

        include_superseded = bool(
            re.search(r"\brev\s*0?3\b", normalized, flags=re.IGNORECASE)
        )

        # Resolve multi-turn follow-ups across prior turns when pronouns/implicit references are used
        prior_msgs = state.get("messages", [])[:-1]
        if prior_msgs and len(normalized.split()) <= 16:
            has_explicit_entity = bool(
                re.search(
                    r"\b(al-\d+|bh-\d+|tx-\d+|coolant|lockout|loto|spindle|chuck|bearing|quarantine|sampling)\b",
                    normalized.lower(),
                )
            )
            is_followup = bool(
                re.search(
                    r"\b(it|its|that|this|they|them|those|same|highest|lowest|maximum|minimum|max|min|rev\s*0?3)\b|what about|who holds",
                    normalized.lower(),
                )
            )
            if is_followup and not has_explicit_entity:
                # Collect up to last 2 substantive human turns + latest AI reply summary for full context
                prior_humans = [
                    str(m.content).strip()
                    for m in prior_msgs
                    if isinstance(m, HumanMessage) and str(m.content).strip()
                ]
                recent_topics = " | ".join(prior_humans[-2:])
                if recent_topics and recent_topics.lower() not in normalized.lower():
                    normalized = f"{normalized} (topic context: {recent_topics})"

        out_of_scope = self.rag_store.is_out_of_scope(normalized)
        path = list(state.get("graph_path", [])) + ["normalize_and_route"]

        return {
            "normalized_query": normalized,
            "include_superseded": include_superseded,
            "grade": "irrelevant" if out_of_scope else "pending",
            "graph_path": path,
        }

    def _route_after_normalize(self, state: AgentState) -> str:
        return "refuse" if state.get("grade") == "irrelevant" else "retrieve"

    def _hybrid_retrieve(self, state: AgentState) -> Dict[str, Any]:
        active_query = state.get("rewritten_query") or state["normalized_query"]
        results, found = self.rag_store.retrieve_with_scores(
            active_query,
            top_k=5,
            include_superseded=state.get("include_superseded", False),
        )
        top_vec = results[0].vector_score if results else 0.0
        top_hyb = results[0].score if results else 0.0
        path = list(state.get("graph_path", [])) + ["hybrid_retrieve"]

        return {
            "search_results": _serialize_results(results),
            "found": found,
            "top_vector_score": top_vec,
            "top_hybrid_score": top_hyb,
            "graph_path": path,
        }

    def _grade_documents(self, state: AgentState) -> Dict[str, Any]:
        results = state.get("search_results", [])
        found = state.get("found", False)
        top_vec = state.get("top_vector_score", 0.0)
        top_hyb = state.get("top_hybrid_score", 0.0)
        retry_count = state.get("retry_count", 0)
        path = list(state.get("graph_path", [])) + ["grade_documents"]

        # Strong match on either vector similarity or hybrid code/phrase score
        if found and results and (top_hyb >= 15.0 or top_vec >= 0.48):
            grade = "relevant"
        # Borderline / weak match: rewrite short or ambiguous query once
        elif retry_count < 1 and (not found or top_vec < 0.48) and len(state["question"].split()) <= 10:
            grade = "ambiguous"
        elif found and results and top_hyb >= 8.0:
            grade = "relevant"
        else:
            grade = "irrelevant"

        return {"grade": grade, "graph_path": path}

    def _route_after_grade(self, state: AgentState) -> str:
        grade = state.get("grade", "irrelevant")
        if grade == "relevant":
            return "generate"
        if grade == "ambiguous":
            return "rewrite"
        return "refuse"

    def _rewrite_query(self, state: AgentState) -> Dict[str, Any]:
        history = self._format_recent_history(state.get("messages", []))
        rewritten = self.llm_engine.rewrite_query(
            state["normalized_query"],
            history=history,
            requested_provider=state.get("provider", "auto"),
        )
        path = list(state.get("graph_path", [])) + ["rewrite_query"]
        return {
            "rewritten_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "graph_path": path,
        }

    def _generate_answer(self, state: AgentState) -> Dict[str, Any]:
        history = self._format_recent_history(state.get("messages", []))
        deserialized = _deserialize_results(state.get("search_results", []))
        out = self.llm_engine.generate_answer(
            query=state["normalized_query"],
            search_results=deserialized,
            found=True,
            requested_provider=state.get("provider", "auto"),
            history=history,
        )
        path = list(state.get("graph_path", [])) + ["generate_answer"]
        return {
            "answer": out["answer"],
            "found": out["found"],
            "confidence": out["confidence"],
            "used_provider": out["provider"],
            "citations": out["citations"],
            "revision_alert": out["revision_alert"],
            "graph_path": path,
        }

    def _verify_grounding(self, state: AgentState) -> Dict[str, Any]:
        answer = (state.get("answer") or "").strip()
        found = state.get("found", False)
        path = list(state.get("graph_path", [])) + ["verify_grounding"]

        # If the LLM itself determined the excerpts lack the answer, route to safe refusal
        if not found or not answer or "not found in documents" in answer.lower():
            return {
                "grounded": False,
                "found": False,
                "graph_path": path,
            }

        return {
            "grounded": True,
            "found": True,
            "graph_path": path,
            "messages": [AIMessage(content=answer)],
        }

    def _route_after_verify(self, state: AgentState) -> str:
        return "done" if state.get("grounded") else "refuse"

    def _refuse_out_of_scope(self, state: AgentState) -> Dict[str, Any]:
        path = list(state.get("graph_path", [])) + ["refuse_out_of_scope"]
        return {
            "answer": REFUSAL_MESSAGE,
            "found": False,
            "grounded": False,
            "confidence": 0.0,
            "used_provider": "LangGraph Corrective Guardrail",
            "citations": [],
            "revision_alert": None,
            "graph_path": path,
            "messages": [AIMessage(content=REFUSAL_MESSAGE)],
        }

    def invoke(
        self,
        question: str,
        provider: str = "auto",
        thread_id: str = "default",
    ) -> Dict[str, Any]:
        """Executes the LangGraph Corrective RAG state machine and returns the API payload."""
        initial_state: AgentState = {
            "question": question,
            "normalized_query": question,
            "rewritten_query": None,
            "provider": provider or "auto",
            "include_superseded": False,
            "retry_count": 0,
            "search_results": [],
            "top_vector_score": 0.0,
            "top_hybrid_score": 0.0,
            "grade": "pending",
            "answer": "",
            "found": False,
            "grounded": False,
            "confidence": 0.0,
            "used_provider": "",
            "citations": [],
            "revision_alert": None,
            "graph_path": [],
            "messages": [HumanMessage(content=question)],
        }

        config = {"configurable": {"thread_id": thread_id or "default"}}
        final_state = self.graph.invoke(initial_state, config=config)

        return {
            "answer": final_state["answer"],
            "found": final_state["found"],
            "confidence": final_state["confidence"],
            "provider": final_state["used_provider"],
            "citations": final_state["citations"],
            "revision_alert": final_state["revision_alert"],
            "graph_path": final_state["graph_path"],
            "rewritten_query": final_state.get("rewritten_query"),
            "retrieval_scores": {
                "top_vector_score": round(final_state.get("top_vector_score", 0.0), 3),
                "top_hybrid_score": round(final_state.get("top_hybrid_score", 0.0), 2),
            },
            "thread_id": thread_id or "default",
        }

