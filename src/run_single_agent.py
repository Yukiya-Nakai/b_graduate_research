import argparse
import asyncio
import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from pydantic import BaseModel, Field, model_validator

from llm_client import StatelessLLMClient
from retriever import HybridRRFRetriever, load_frozen_corpus
from schemas import StrategyExperimentResult

# ==========================================
# 実験設定（Single-Agent RAG ベースライン：3 Core モデル比較用）
# ==========================================
DEFAULT_BENCHMARK_PATH = Path("data/en_benchmark_1000.json")
SMOKE_BENCHMARK_PATH = Path("data/en_smoke_25.json")
CORPUS_PATH = Path("data/en_corpus.json")
INDEX_NAME = "en"

# 3コアモデルのAPI設定（Multi-Agent実験と完全同一：思考 OFF・seed=42）
CORE_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemma4_26b": {
        "backend": "openai",
        "model_name": "google/gemma-4-26b-a4b-it",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "seed": 42,
        "extra_body": {
            "reasoning": {"enabled": False},
            "provider": {
                "order": ["deepinfra"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        },
    },
    "qwen38_27b": {
        "backend": "openai",
        "model_name": "qwen/qwen3.8-27b",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "seed": 42,
        "extra_body": {
            "reasoning": {"enabled": False},
            "provider": {
                "order": ["deepinfra"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        },
    },
    "gpt61_terra": {
        "backend": "openai",
        "model_name": "gpt-6.1-terra",
        "api_key_env": "OPENAI_API_KEY",
        "temperature": None,
        "reasoning_effort": "none",  # 思考 OFF 統一
        "service_tier": "flex",      # 半額ティア（急ぐ場合は "default" へ変更）
        "seed": 42,
        "timeout": 180.0,
    },
}

DEFAULT_TARGET_CORES = ["gemma4_26b", "qwen38_27b", "gpt61_terra"]
DEFAULT_TOP_KS = [3, 9]  # k=3: 1検索あたり同一幅 / k=9: Multi-Agent(約3タスク×3文書)と総文書数統制
DEFAULT_MAX_CONCURRENT_RUNS = 8
RETRIEVER_DEVICE = "cpu"
OUTPUT_DIR = Path("results")

# Multi-Agent Synthesizer と同等の厳格な根拠限定・短答制約プロンプト
SINGLE_AGENT_SYSTEM_PROMPT = """You are a strict, evidence-grounded Question Answering agent in a Retrieval-Augmented Generation (RAG) benchmark.

Rules:
1. Answer the user's question using ONLY the provided retrieved documents.
2. STRICTLY FORBIDDEN: Do NOT use your internal parametric knowledge or external world knowledge to fill in missing facts, bridge unstated links, or guess answers not explicitly supported by the provided documents.
3. If the provided documents do not contain enough evidence to conclusively answer the question, set "is_sufficient" to false and set "final_answer" to "INSUFFICIENT_INFO".
4. If the evidence is sufficient, set "is_sufficient" to true, explain your step-by-step reasoning citing exact DocIDs in "reasoning_process", and output ONLY the minimal, canonical short answer in "final_answer" (e.g., entity name, date, year, number, or "Yes"/"No") with NO full sentences, NO extra commentary, and NO trailing punctuation.
5. In "used_doc_ids", list the exact DocID strings of the documents you actually relied on (empty list if insufficient).
"""


class SingleAgentAnswerOutput(BaseModel):
    is_sufficient: bool = Field(
        description="True if the retrieved documents provide sufficient evidence to answer the question; otherwise False."
    )
    reasoning_process: str = Field(
        description="Concise step-by-step reasoning grounded strictly in the retrieved documents, citing DocIDs."
    )
    final_answer: str = Field(
        description="Minimal short answer (entity name, date, number, Yes/No) or 'INSUFFICIENT_INFO' if insufficient."
    )
    used_doc_ids: List[str] = Field(
        description="Exact DocID strings of the retrieved documents used to support the answer."
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_doc_ids(cls, data: Any) -> Any:
        if isinstance(data, dict) and "used_doc_ids" in data:
            uds = data["used_doc_ids"]
            if isinstance(uds, list):
                data = dict(data)
                data["used_doc_ids"] = [str(x) for x in uds if x is not None]
            elif uds is not None:
                data = dict(data)
                data["used_doc_ids"] = [str(uds)]
        return data


def _normalize_doc_item(item: Any) -> Tuple[str, str, str]:
    """retriever の返却要素（Document/dict/(doc, score)等）から (doc_id, title, text) を抽出する。"""
    if isinstance(item, tuple) and len(item) >= 1:
        item = item[0]

    def _get(obj: Any, keys: List[str], default: str = "") -> str:
        for k in keys:
            if isinstance(obj, dict) and k in obj and obj[k] is not None:
                return str(obj[k])
            if hasattr(obj, k) and getattr(obj, k) is not None:
                return str(getattr(obj, k))
        return default

    doc_id = _get(item, ["doc_id", "id", "chunk_id"], default="unknown_doc")
    title = _get(item, ["title", "doc_title"], default="")
    text = _get(item, ["text", "content", "page_content", "passage"], default=str(item))
    return doc_id, title, text


def retrieve_documents(retriever: HybridRRFRetriever, query: str, top_k: int) -> List[Tuple[str, str, str]]:
    """HybridRRFRetriever のメソッド名差異（search / retrieve 等）を吸収して top_k 文書を取得する。"""
    fn = None
    for cand in ("search", "retrieve", "query", "get_relevant_documents"):
        if hasattr(retriever, cand) and callable(getattr(retriever, cand)):
            fn = getattr(retriever, cand)
            break
    if fn is None:
        raise AttributeError(
            f"HybridRRFRetriever に検索メソッドが見つかりません: {dir(retriever)}"
        )

    sig = inspect.signature(fn)
    params = sig.parameters
    if "top_k" in params:
        raw_results = fn(query, top_k=top_k)
    elif "k" in params:
        raw_results = fn(query, k=top_k)
    else:
        raw_results = fn(query, top_k)

    return [_normalize_doc_item(x) for x in raw_results]


def build_user_prompt(query: str, docs: List[Tuple[str, str, str]]) -> str:
    doc_blocks = []
    for idx, (doc_id, title, text) in enumerate(docs, start=1):
        header = f"[Document {idx}] DocID: {doc_id}"
        if title:
            header += f" | Title: {title}"
        doc_blocks.append(f"{header}\n{text}")
    context_str = "\n\n".join(doc_blocks) if doc_blocks else "(No documents retrieved)"
    return (
        f"Question:\n{query}\n\n"
        f"Retrieved Documents:\n{context_str}\n\n"
        "Answer the question strictly based on the Retrieved Documents above."
    )


def load_completed_keys(jsonl_path: Path) -> Set[Tuple[str, str]]:
    completed: Set[Tuple[str, str]] = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                completed.add((obj["question_id"], obj["strategy_name"]))
            except Exception:
                continue
    return completed


async def run_single_agent_for_core(
    core_key: str,
    top_k: int,
    questions: List[Dict[str, Any]],
    retriever: HybridRRFRetriever,
    benchmark_path: Path,
    max_concurrent_runs: int,
) -> None:
    core_cfg = CORE_PRESETS[core_key]
    core_llm = StatelessLLMClient(**core_cfg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    strategy_name = f"single_agent_k{top_k}"
    run_tag = f"{benchmark_path.stem}__{core_key}__{strategy_name}"
    out_jsonl = OUTPUT_DIR / f"{run_tag}.jsonl"
    err_jsonl = OUTPUT_DIR / f"{run_tag}_errors.jsonl"
    completed_keys = load_completed_keys(out_jsonl)

    jobs = [q for q in questions if (q["question_id"], strategy_name) not in completed_keys]
    print(
        f"\n{'=' * 72}\n"
        f"Single-Agent 実験開始: {run_tag}\n"
        f"  Coreモデル: {core_cfg['model_name']} | top_k: {top_k} | 並列数: {max_concurrent_runs}\n"
        f"  総問数: {len(questions)} | 完了済みスキップ: {len(completed_keys)} | 今回実行: {len(jobs)}\n"
        f"{'=' * 72}"
    )
    if not jobs:
        print("  -> 全問完了済みのためスキップします。")
        return

    sem = asyncio.Semaphore(max_concurrent_runs)
    file_lock = asyncio.Lock()
    done_counter = 0
    error_counter = 0
    t_start = time.perf_counter()

    async def execute_one(q_item: Dict[str, Any]) -> None:
        nonlocal done_counter, error_counter
        async with sem:
            t0 = time.perf_counter()
            qid = q_item["question_id"]
            query = q_item["question"]
            try:
                # 1. 原クエリで直接検索（クエリ分割なし）
                docs = await asyncio.to_thread(retrieve_documents, retriever, query, top_k)
                retrieved_doc_ids = [d[0] for d in docs]

                # 2. Coreモデル単体で直接回答生成
                user_prompt = build_user_prompt(query, docs)
                ans: SingleAgentAnswerOutput = await core_llm.call_structured(
                    system_prompt=SINGLE_AGENT_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=SingleAgentAnswerOutput,
                )
                elapsed = round(time.perf_counter() - t0, 3)

                final_answer = ans.final_answer.strip() if ans.is_sufficient else "INSUFFICIENT_INFO"
                task_status = "SUCCESS" if ans.is_sufficient else "INSUFFICIENT_INFO"

                record_dict: Dict[str, Any] = {
                    "question_id": qid,
                    "source": q_item.get("source", ""),
                    "topology_type": q_item.get("topology_type", ""),
                    "gold_answer": str(q_item.get("gold_answer", "")),
                    "gold_answer_aliases": q_item.get(
                        "gold_answer_aliases", [str(q_item.get("gold_answer", ""))]
                    ),
                    "gold_doc_titles": q_item.get("gold_doc_titles", []),
                    "strategy_name": strategy_name,
                    "core_model": core_cfg["model_name"],
                    "worker_model": core_cfg["model_name"],
                    "original_query": query,
                    "query_plan": {
                        "plan_rationale": f"Single-Agent RAG baseline (no query decomposition, top_k={top_k}).",
                        "tasks": [
                            {
                                "task_id": "task_1",
                                "sub_query": query,
                                "dependencies": [],
                                "expected_outcome": "Direct answer from retrieved documents.",
                            }
                        ],
                    },
                    "task_results": {
                        "task_1": {
                            "task_id": "task_1",
                            "assigned_agent_id": "single_agent",
                            "execution_time_sec": elapsed,
                            "original_sub_query": query,
                            "resolved_query": query,
                            "status": task_status,
                            "answer": final_answer,
                            "retrieved_doc_ids": retrieved_doc_ids,
                            "used_doc_ids": ans.used_doc_ids,
                            "missing_reason": "" if ans.is_sufficient else "Insufficient evidence in retrieved documents.",
                        }
                    },
                    "final_output": {
                        "is_sufficient": ans.is_sufficient,
                        "reasoning_process": ans.reasoning_process,
                        "final_answer": final_answer,
                        "supporting_task_ids": ["task_1"] if ans.is_sufficient else [],
                    },
                    "total_time_sec": round(time.perf_counter() - t0, 2),
                }

                # 既存の StrategyExperimentResult スキーマと互換検証
                try:
                    dumped = StrategyExperimentResult.model_validate(record_dict).model_dump()
                except Exception:
                    dumped = record_dict

                async with file_lock:
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dumped, ensure_ascii=False) + "\n")
                    done_counter += 1
                    if done_counter % 50 == 0 or done_counter == len(jobs):
                        elapsed_min = (time.perf_counter() - t_start) / 60.0
                        print(
                            f"  [{core_key} | k={top_k}] {done_counter}/{len(jobs)} 完了 ({elapsed_min:.1f}分, Err:{error_counter}) "
                            f"| Core: {core_llm.get_usage_summary()}"
                        )
            except Exception as e:
                async with file_lock:
                    error_counter += 1
                    with err_jsonl.open("a", encoding="utf-8") as ef:
                        ef.write(
                            json.dumps(
                                {"question_id": qid, "strategy_name": strategy_name, "error": str(e)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    print(f"  [Error] {core_key} / {qid} / {strategy_name}: {e}")

    await asyncio.gather(*(execute_one(q) for q in jobs))

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"完了: {run_tag}（所要時間: {total_min:.1f}分 | 成功: {done_counter} | エラー: {error_counter}）")
    print(f"  Core 最終トークン: {core_llm.get_usage_summary()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-Agent RAG ベースライン実行スクリプト（3 Core モデル比較用）"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="25問スモークテスト（data/en_smoke_25.json）を実行する",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="ベンチマークJSONの明示指定（未指定時は本番1,000問）",
    )
    parser.add_argument(
        "--cores",
        nargs="+",
        choices=list(CORE_PRESETS.keys()),
        default=DEFAULT_TARGET_CORES,
        help="実行対象のCoreモデル（既定: 3モデルすべて）",
    )
    parser.add_argument(
        "--top-k",
        nargs="+",
        type=int,
        default=DEFAULT_TOP_KS,
        help="取得文書数リスト（既定: 3 9。k=3=1検索同一幅、k=9=総文書数統制）",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_RUNS,
        help="同時実行数（既定: 8）",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.benchmark is not None:
        benchmark_path = args.benchmark
    elif args.smoke:
        benchmark_path = SMOKE_BENCHMARK_PATH
    else:
        benchmark_path = DEFAULT_BENCHMARK_PATH

    questions: List[Dict[str, Any]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    corpus = load_frozen_corpus(CORPUS_PATH)
    retriever = HybridRRFRetriever(
        documents=corpus,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        index_name=INDEX_NAME,
        batch_size=32,
        device=RETRIEVER_DEVICE,
    )

    for top_k in args.top_k:
        for core_key in args.cores:
            await run_single_agent_for_core(
                core_key=core_key,
                top_k=top_k,
                questions=questions,
                retriever=retriever,
                benchmark_path=benchmark_path,
                max_concurrent_runs=args.concurrency,
            )


if __name__ == "__main__":
    asyncio.run(main())
