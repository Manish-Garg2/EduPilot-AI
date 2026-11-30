"""RAG Evaluation Framework service for EduPilot AI."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from config.settings import AppConfig
from database.db import DatabaseManager
from services.rag_service import RAGService
from services.rate_limiter import SessionRateLimiter


class EvaluationService:
    """Executes benchmark test cases against the RAG pipeline and exports metrics."""

    def __init__(
        self,
        config: AppConfig,
        db: DatabaseManager,
        rag_service: RAGService,
    ) -> None:
        self.config = config
        self.db = db
        self.rag_service = rag_service

    def load_test_cases(self, path: Optional[Path] = None) -> List[Dict[str, Any]]:
        target = path or (self.config.evaluation_dir / "test_cases.json")
        if not target.exists():
            return []
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("test_cases", [])

    def run_evaluation(
        self,
        test_cases: Optional[List[Dict[str, Any]]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        persist_results: bool = True,
        allow_live_llm: bool = True,
        rate_limiter: Optional[SessionRateLimiter] = None,
    ) -> Dict[str, Any]:
        """Run evaluation suite without contaminating live student analytics logs."""
        cases = test_cases if test_cases is not None else self.load_test_cases()
        if not cases:
            raise ValueError("No evaluation test cases found in evaluation/test_cases.json.")

        effective_persist = bool(persist_results) and self.rag_service.config.can_persist_telemetry()
        run_id = f"eval-{uuid.uuid4().hex[:8]}"
        rows: List[Dict[str, Any]] = []
        total = len(cases)

        for idx, case in enumerate(cases, start=1):
            case_id = str(case["id"])
            category = str(case["category"])
            question = str(case["question"])
            expected_doc = case.get("expected_document")
            expected_page = case.get("expected_page")
            expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
            expect_unsupported = bool(case.get("expect_unsupported", False))

            case_allow_live = bool(allow_live_llm)
            if case_allow_live and rate_limiter is not None and not rate_limiter.can_make_request(1):
                case_allow_live = False

            # Evaluate RAG pipeline (log_query=False so eval doesn't pollute student insights)
            rag_out = self.rag_service.answer_question(
                query=question,
                session_id=f"eval-{run_id}",
                response_mode="Detailed Learning",
                log_query=False,
                force_demo_mode=not case_allow_live,
            )

            if (
                rate_limiter is not None
                and not rag_out.is_demo_mode
                and rag_out.supported_status != "insufficient_evidence"
            ):
                rate_limiter.consume(1)

            retrieved_docs = [s.document_name for s in rag_out.sources]
            retrieved_pages = [(s.document_name, int(s.page_number)) for s in rag_out.sources]
            combined_context = " ".join(s.text.lower() for s in rag_out.sources)

            # 1. Retrieval relevance & document match
            if expect_unsupported:
                retrieval_pass = rag_out.supported_status == "insufficient_evidence"
                retrieval_result = "Pass (Correctly Unmatched)" if retrieval_pass else "Fail (False Positive Retrieval)"
                relevance_score = round(1.0 - rag_out.top_similarity, 4) if retrieval_pass else round(rag_out.top_similarity, 4)
            else:
                doc_hit = (expected_doc in retrieved_docs) if expected_doc else bool(rag_out.sources)
                retrieval_pass = doc_hit and bool(rag_out.sources)
                retrieval_result = "Pass" if retrieval_pass else "Miss"
                relevance_score = round(rag_out.top_similarity, 4)

            # 2. Context coverage (fraction of expected concepts found in retrieved chunks)
            if expect_unsupported:
                coverage_score = 1.0 if rag_out.supported_status == "insufficient_evidence" else 0.0
            elif expected_keywords:
                hits = sum(1 for kw in expected_keywords if kw in combined_context)
                coverage_score = round(hits / len(expected_keywords), 4)
            else:
                coverage_score = 1.0 if rag_out.sources else 0.0

            # 3. Citation correctness
            if expect_unsupported:
                citation_result = "N/A (Unsupported Fallback)" if rag_out.supported_status == "insufficient_evidence" else "Fail (Unexpected Citation)"
            elif expected_doc and expected_page is not None:
                page_hit = (expected_doc, int(expected_page)) in retrieved_pages
                doc_in_answer = expected_doc.lower() in rag_out.answer.lower()
                if page_hit and doc_in_answer:
                    citation_result = "Pass (Doc + Page)"
                elif page_hit:
                    citation_result = "Partial (Source Page Retrieved)"
                else:
                    citation_result = "Miss"
            elif expected_doc:
                citation_result = "Pass" if expected_doc in retrieved_docs else "Miss"
            else:
                citation_result = "N/A"

            # 4. Unsupported-question handling
            if expect_unsupported:
                unsupported_result = (
                    "Pass"
                    if rag_out.supported_status == "insufficient_evidence"
                    else "Fail"
                )
            else:
                unsupported_result = (
                    "Pass"
                    if rag_out.supported_status != "insufficient_evidence"
                    else "Fail (False Refusal)"
                )

            # 5. Groundedness explicitly requires human judgement
            mode_tag = "Demo Mode" if rag_out.is_demo_mode else "Live LLM"
            groundedness_review = f"Requires Human Review ({mode_tag})"

            if effective_persist:
                self.db.insert_evaluation_result(
                    run_id=run_id,
                    test_case_id=case_id,
                    category=category,
                    retrieval_result=retrieval_result,
                    retrieval_relevance_score=relevance_score,
                    context_coverage_score=coverage_score,
                    citation_result=citation_result,
                    unsupported_handling_result=unsupported_result,
                    groundedness_review=groundedness_review,
                    response_time=rag_out.response_time,
                )

            rows.append(
                {
                    "run_id": run_id,
                    "test_case_id": case_id,
                    "category": category,
                    "question": question,
                    "expected_document": expected_doc or "None (Unsupported)",
                    "expected_page": expected_page if expected_page is not None else "-",
                    "retrieved_count": rag_out.retrieval_count,
                    "top_similarity": rag_out.top_similarity,
                    "retrieval_result": retrieval_result,
                    "context_coverage_score": coverage_score,
                    "citation_result": citation_result,
                    "unsupported_handling_result": unsupported_result,
                    "groundedness_review": groundedness_review,
                    "response_time_sec": round(rag_out.response_time, 4),
                }
            )

            if progress_callback:
                progress_callback(idx, total)

        df = pd.DataFrame(rows)
        csv_path = self.config.evaluation_dir / "evaluation_results.csv"
        if effective_persist:
            df.to_csv(csv_path, index=False)

        supported_df = df[df["expected_document"] != "None (Unsupported)"]
        unsupported_df = df[df["expected_document"] == "None (Unsupported)"]

        summary = {
            "run_id": run_id,
            "total_cases": len(df),
            "retrieval_pass_rate": round(
                (df["retrieval_result"].str.startswith("Pass").sum() / len(df)) * 100.0, 1
            ),
            "avg_context_coverage": round(float(df["context_coverage_score"].mean()) * 100.0, 1),
            "avg_supported_context_coverage": round(
                float(supported_df["context_coverage_score"].mean()) * 100.0, 1
            )
            if not supported_df.empty
            else 0.0,
            "citation_pass_rate": round(
                (
                    supported_df["citation_result"].str.startswith("Pass").sum()
                    / max(1, len(supported_df))
                )
                * 100.0,
                1,
            ),
            "unsupported_pass_rate": round(
                (
                    (unsupported_df["unsupported_handling_result"] == "Pass").sum()
                    / max(1, len(unsupported_df))
                )
                * 100.0,
                1,
            ),
            "human_reviewed_groundedness": "Not Conducted (Requires Human Review)",
            "live_llm_used": self.rag_service.llm_service.is_live_available(),
            "avg_latency_sec": round(float(df["response_time_sec"].mean()), 3),
            "csv_path": str(csv_path),
        }

        return {"summary": summary, "results_df": df}
