import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from agents import SearchWorkerAgent, SynthesizerAgent
from llm_client import StatelessLLMClient
from orchestrator import MultiAgentDAGOrchestrator
from retriever import HybridRRFRetriever, load_frozen_corpus
from router import ROUTING_STRATEGIES, RoutingAgent
from schemas import StrategyExperimentResult

# ==========================================
# 実験設定（まずは en_smoke_25.json でAPI疎通を確認 -> 本番は en_benchmark_1000.json）
# ==========================================
BENCHMARK_PATH = Path("data/en_benchmark_1000.json")
CORPUS_PATH = Path("data/en_corpus.json")
INDEX_NAME = "en"

# 3コアモデルのAPI設定（OpenRouter上の正確なスラッグ・プロバイダ名はアカウント画面で最終確認）
CORE_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemma4_26b": {
        "backend": "openai",
        "model_name": "google/gemma-4-26b-a4b-it",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "temperature": 0.0,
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
        "temperature": 0.0,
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
        "temperature": 0.0,
        "reasoning_effort": "none",  # ★ "low" -> "none" で思考OFFに統一
        "service_tier": "flex",
        "seed": 42,
        "timeout": 180.0,
    },
}

# 固定検索エージェント（Gemma 4 E4B API）
WORKER_CONFIG: Dict[str, Any] = {
    "backend": "openai",
    "model_name": "google/gemma-3-4b-it",
    "api_key_env": "OPENROUTER_API_KEY",
    "base_url": "https://openrouter.ai/api/v1",
    "structured_mode": "json_object",  # ★全試行を JSON Mode で統一
    "max_tokens": 768,
    "seed": 42,
    "extra_body": {
        "provider": {
            "order": ["deepinfra"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    },
}

# 順次実行するコアモデル一覧（1モデルずつ回したい場合はリストを1件に絞る）
TARGET_CORES = ["gemma4_26b", "qwen38_27b", "gpt61_terra"]

NUM_SEARCH_AGENTS = 5
MAX_CONCURRENT_RUNS = 10  # レート制限429が出る場合は 5~8 に下げる
RETRIEVER_TOP_K = 3
RETRIEVER_DEVICE = "cpu"  # 完全API運用でGPUが空くためCUDAで高速検索
OUTPUT_DIR = Path("results")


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


async def run_for_core_model(
    core_key: str,
    questions: List[Dict[str, Any]],
    retriever: HybridRRFRetriever,
) -> None:
    core_cfg = CORE_PRESETS[core_key]
    core_llm = StatelessLLMClient(**core_cfg)
    worker_llm = StatelessLLMClient(**WORKER_CONFIG)
    router = RoutingAgent(llm_client=core_llm)
    synthesizer = SynthesizerAgent(llm_client=core_llm)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = f"{BENCHMARK_PATH.stem}__{core_key}__gemma3_4b"
    out_jsonl = OUTPUT_DIR / f"{run_tag}.jsonl"
    err_jsonl = OUTPUT_DIR / f"{run_tag}_errors.jsonl"
    completed_keys = load_completed_keys(out_jsonl)

    jobs = [
        (q, s_name)
        for q in questions
        for s_name in ROUTING_STRATEGIES.keys()
        if (q["question_id"], s_name) not in completed_keys
    ]
    total_jobs = len(questions) * len(ROUTING_STRATEGIES)
    print(
        f"\n{'=' * 72}\n"
        f"実験開始: {run_tag}\n"
        f"  総ラン数: {total_jobs} | 完了済みスキップ: {len(completed_keys)} | 今回実行: {len(jobs)}\n"
        f"{'=' * 72}"
    )
    if not jobs:
        print("  -> 全ラン完了済みのためスキップします。")
        return

    sem = asyncio.Semaphore(MAX_CONCURRENT_RUNS)
    file_lock = asyncio.Lock()
    done_counter = 0
    t_start = time.perf_counter()

    async def execute_one(q_item: Dict[str, Any], strategy_name: str) -> None:
        nonlocal done_counter
        async with sem:
            t0 = time.perf_counter()
            qid = q_item["question_id"]
            query = q_item["question"]
            try:
                search_agents = [
                    SearchWorkerAgent(
                        agent_id=f"search_agent_{i}",
                        retriever=retriever,
                        llm_client=worker_llm,
                        top_k=RETRIEVER_TOP_K,
                    )
                    for i in range(1, NUM_SEARCH_AGENTS + 1)
                ]
                orchestrator = MultiAgentDAGOrchestrator(search_agents=search_agents, verbose=False)

                plan = await router.generate_plan(query=query, strategy_name=strategy_name)
                task_results = await orchestrator.execute_plan(plan)
                final_output = await synthesizer.synthesize(
                    original_query=query,
                    plan=plan,
                    execution_results=task_results,
                )

                record = StrategyExperimentResult(
                    question_id=qid,
                    source=q_item.get("source", ""),
                    topology_type=q_item.get("topology_type", ""),
                    gold_answer=str(q_item.get("gold_answer", "")),
                    gold_answer_aliases=q_item.get("gold_answer_aliases", [str(q_item.get("gold_answer", ""))]),
                    gold_doc_titles=q_item.get("gold_doc_titles", []),
                    strategy_name=strategy_name,
                    core_model=core_cfg["model_name"],
                    worker_model=WORKER_CONFIG["model_name"],
                    original_query=query,
                    query_plan=plan,
                    task_results=task_results,
                    final_output=final_output,
                    total_time_sec=round(time.perf_counter() - t0, 2),
                )

                async with file_lock:
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
                    done_counter += 1
                    if done_counter % 20 == 0 or done_counter == len(jobs):
                        elapsed_min = (time.perf_counter() - t_start) / 60.0
                        print(
                            f"  [{core_key}] {done_counter}/{len(jobs)} 完了 ({elapsed_min:.1f}分) "
                            f"| Core: {core_llm.get_usage_summary()} "
                            f"| Worker: {worker_llm.get_usage_summary()}"
                        )
            except Exception as e:
                async with file_lock:
                    with err_jsonl.open("a", encoding="utf-8") as ef:
                        ef.write(
                            json.dumps(
                                {"question_id": qid, "strategy_name": strategy_name, "error": str(e)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    print(f"  [Error] {core_key} / {qid} / {strategy_name}: {e}")

    await asyncio.gather(*(execute_one(q, s) for q, s in jobs))

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"完了: {run_tag}（所要時間: {total_min:.1f}分）")
    print(f"  Core  最終トークン: {core_llm.get_usage_summary()}")
    print(f"  Worker最終トークン: {worker_llm.get_usage_summary()}")


async def main() -> None:
    questions: List[Dict[str, Any]] = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    corpus = load_frozen_corpus(CORPUS_PATH)
    retriever = HybridRRFRetriever(
        documents=corpus,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        index_name=INDEX_NAME,
        batch_size=32,
        device=RETRIEVER_DEVICE,
    )
    for core_key in TARGET_CORES:
        await run_for_core_model(core_key, questions, retriever)


if __name__ == "__main__":
    asyncio.run(main())
