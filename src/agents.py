import asyncio
import time
from typing import Dict, List

from llm_client import StatelessLLMClient
from retriever import BaseRetriever
from schemas import (
    Document,
    FinalAnswerOutput,
    QueryPlan,
    RewrittenQueryOutput,
    SubTask,
    TaskExecutionResult,
    WorkerExtractionOutput,
)

PROMPT_RESOLVE_QUERY = """You are the query resolution module of a multi-agent RAG system.
Using the results of prerequisite tasks, rewrite the current sub-query into a concrete, self-contained English search query by resolving all references and placeholders.
If the current sub-query can be answered purely by reasoning, calculation, or comparison over the prerequisite results without retrieving new documents, set needs_retrieval=False.
Keep resolved_query concise and in English."""

PROMPT_STRICT_WORKER = """You are a strict-grounding extraction agent in a multi-agent RAG system.
Follow these rules strictly:
1. Answer ONLY using facts explicitly stated in [Retrieved Documents] and [Prerequisite Task Results].
2. NEVER use outside or prior knowledge to fill in missing facts.
3. If the provided context does not contain enough evidence to satisfy [Expected Outcome], set status="INSUFFICIENT_INFO", answer="NOT_FOUND", and give a one-sentence missing_reason.
4. Keep answer concise (only the essential fact/entity/value in English) and keep missing_reason empty or at most one short sentence."""

PROMPT_SYNTHESIZER = """You are the final answer synthesizer of a multi-agent RAG system.
Synthesize the final answer to the original user query strictly based on the reports from the search worker agents.

Strict Constraints:
1. NEVER use prior knowledge to fill in facts missing from the worker reports.
2. If critical subtasks have status INSUFFICIENT_INFO or DEPENDENCY_FAILED such that the final answer cannot be determined, set is_sufficient=False and output "INSUFFICIENT_INFO" as final_answer.
3. If reports conflict, reconcile them in reasoning_process using used_doc_ids.
4. Put all explanation and reasoning ONLY in reasoning_process. For final_answer, output ONLY the minimal direct answer (e.g., an entity name, number, date, or Yes/No) in English with no preamble or full sentences."""


class SearchWorkerAgent:
    def __init__(
        self,
        agent_id: str,
        retriever: BaseRetriever,
        llm_client: StatelessLLMClient,
        top_k: int = 3,
    ):
        self.agent_id = agent_id
        self.retriever = retriever
        self.llm = llm_client
        self.top_k = top_k

    async def execute_task(
        self,
        task: SubTask,
        parent_results: Dict[str, TaskExecutionResult],
    ) -> TaskExecutionResult:
        start_time = time.perf_counter()
        needs_retrieval = True
        resolved_query = task.sub_query
        parent_context_str = "None (independent task)"

        if task.dependencies:
            failed_parents = [
                pid for pid in task.dependencies
                if parent_results[pid].status != "SUCCESS"
            ]
            if failed_parents:
                return TaskExecutionResult(
                    task_id=task.task_id,
                    assigned_agent_id=self.agent_id,
                    execution_time_sec=round(time.perf_counter() - start_time, 3),
                    original_sub_query=task.sub_query,
                    resolved_query=task.sub_query,
                    status="DEPENDENCY_FAILED",
                    answer="DEPENDENCY_FAILED",
                    missing_reason=f"Blocked by failed prerequisite tasks: {failed_parents}",
                )

            parent_context_str = "\n".join(
                f"- [{pid}] Query: {parent_results[pid].resolved_query}\n  Result: {parent_results[pid].answer}"
                for pid in task.dependencies
            )
            resolve_prompt = (
                f"[Prerequisite Task Results]\n{parent_context_str}\n\n"
                f"[Current Sub-Query]\n{task.sub_query}\n\n"
                f"[Expected Outcome]\n{task.expected_outcome}"
            )
            rewritten = await self.llm.call_structured(
                PROMPT_RESOLVE_QUERY, resolve_prompt, RewrittenQueryOutput
            )
            needs_retrieval = rewritten.needs_retrieval
            resolved_query = rewritten.resolved_query

        retrieved_docs: List[Document] = []
        if needs_retrieval:
            retrieved_docs = await asyncio.to_thread(
                self.retriever.retrieve, resolved_query, self.top_k
            )

        docs_str = (
            "\n\n".join(f"[DocID: {d.doc_id}]\n{d.content}" for d in retrieved_docs)
            if retrieved_docs else "(No documents retrieved)"
        )

        worker_prompt = (
            f"[Query]\n{resolved_query}\n\n"
            f"[Expected Outcome]\n{task.expected_outcome}\n\n"
            f"[Prerequisite Task Results]\n{parent_context_str}\n\n"
            f"[Retrieved Documents]\n{docs_str}"
        )
        extraction = await self.llm.call_structured(
            PROMPT_STRICT_WORKER, worker_prompt, WorkerExtractionOutput
        )

        return TaskExecutionResult(
            task_id=task.task_id,
            assigned_agent_id=self.agent_id,
            execution_time_sec=round(time.perf_counter() - start_time, 3),
            original_sub_query=task.sub_query,
            resolved_query=resolved_query,
            status=extraction.status,
            answer=extraction.answer,
            retrieved_doc_ids=[d.doc_id for d in retrieved_docs],
            used_doc_ids=extraction.used_doc_ids,
            missing_reason=extraction.missing_reason,
        )


class SynthesizerAgent:
    def __init__(self, llm_client: StatelessLLMClient):
        self.llm = llm_client

    async def synthesize(
        self,
        original_query: str,
        plan: QueryPlan,
        execution_results: Dict[str, TaskExecutionResult],
    ) -> FinalAnswerOutput:
        reports = []
        for task in plan.tasks:
            res = execution_results[task.task_id]
            reports.append(
                f"### Task ID: {res.task_id} (Agent: {res.assigned_agent_id})\n"
                f"- Original Sub-Query: {res.original_sub_query}\n"
                f"- Resolved Query: {res.resolved_query}\n"
                f"- Status: {res.status}\n"
                f"- Answer: {res.answer}\n"
                f"- Used Doc IDs: {res.used_doc_ids}\n"
                f"- Missing/Failure Reason: {res.missing_reason or 'None'}"
            )

        user_prompt = (
            f"[Original User Query]\n{original_query}\n\n"
            f"[Routing Plan Rationale]\n{plan.plan_rationale}\n\n"
            f"[Worker Execution Reports]\n" + "\n\n".join(reports)
        )

        return await self.llm.call_structured(
            PROMPT_SYNTHESIZER, user_prompt, FinalAnswerOutput
        )
