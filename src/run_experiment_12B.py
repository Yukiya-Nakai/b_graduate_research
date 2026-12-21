import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agents import SearchWorkerAgent, SynthesizerAgent
from llm_client import StatelessLLMClient
from orchestrator import MultiAgentDAGOrchestrator
from retriever import HybridRRFRetriever, load_frozen_corpus
from router import ROUTING_STRATEGIES, RoutingAgent
from schemas import QueryPlan, StrategyExperimentResult

# ==========================================
# 実験設定（Gemma 3 12B Worker スケーリング実験）
# ==========================================
DEFAULT_BENCHMARK_PATH = Path("data/en_benchmark_1000.json")
SMOKE_BENCHMARK_PATH = Path("data/en_smoke_25.json")
CORPUS_PATH = Path("data/en_corpus.json")
INDEX_NAME = "en"

# 出力ファイル識別子（既存の gemma3_4b.jsonl を上書きしないよう分離）
WORKER_TAG = "gemma3_12b"

# 既存 4B 実験の QueryPlan を再利用する設定（None にすると Router からフル再実行）
DEFAULT_REPLAY_FROM_WORKER: Optional[str] = "gemma3_4b"

# 3コアモデルのAPI設定（全モデル思考 OFF 統一）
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

# 検索エージェント設定（Gemma 3 12B API / 非推論モデル・JSON Mode 統一）
WORKER_CONFIG: Dict[str, Any] = {
    "backend": "openai",
    "model_name": "google/gemma-3-12b-it",
    "api_key_env": "OPENROUTER_API_KEY",
    "base_url": "https://openrouter.ai/api/v1",
    "structured_mode": "json_object",  # 4B実験と同一条件を維持
    "max_tokens": 768,
    "seed": 42,
    "extra_body": {
        "provider": {
            # DeepInfra が対象モデル未提供の場合は endpoints 確認結果の安価・安定プロバイダへ変更
            "order": ["deepinfra"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    },
}

# 順次実行するコアモデル一覧
DEFAULT_TARGET_CORES = ["gemma4_26b", "qwen38_27b", "gpt61_terra"]

NUM_SEARCH_AGENTS = 5
DEFAULT_MAX_CONCURRENT_RUNS = 6  # DeepInfra 429 対策として 10 -> 6 に抑制（補完時は --concurrency 4 推奨）
RETRIEVER_TOP_K = 3
RETRIEVER_DEVICE = "cpu"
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


def load_saved_plans(jsonl_path: Path) -> Dict[Tuple[str, str], QueryPlan]:
    """既存実験ログから (question_id, strategy_name) -> QueryPlan を読み込む。"""
    plans: Dict[Tuple[str, str], QueryPlan] = {}
    if not jsonl_path.exists():
        return plans
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                key = (obj["question_id"], obj["strategy_name"])
                plans[key] = QueryPlan.model_validate(obj["query_plan"])
            except Exception:
                continue
    return plans


async def run_for_core_model(
    core_key: str,
    questions: List[Dict[str, Any]],
    retriever: HybridRRFRetriever,
    benchmark_path: Path,
    max_concurrent_runs: int,
    replay_from_worker: Optional[str],
) -> None:
    core_cfg = CORE_PRESETS[core_key]
    core_llm = StatelessLLMClient(**core_cfg)
    worker_llm = StatelessLLMClient(**WORKER_CONFIG)
    router = RoutingAgent(llm_client=core_llm)
    synthesizer = SynthesizerAgent(llm_client=core_llm)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = f"{benchmark_path.stem}__{core_key}__{WORKER_TAG}"
    out_jsonl = OUTPUT_DIR / f"{run_tag}.jsonl"
    err_jsonl = OUTPUT_DIR / f"{run_tag}_errors.jsonl"
    completed_keys = load_completed_keys(out_jsonl)

    saved_plans: Dict[Tuple[str, str], QueryPlan] = {}
    if replay_from_worker:
        src_jsonl = OUTPUT_DIR / f"{benchmark_path.stem}__{core_key}__{replay_from_worker}.jsonl"
        saved_plans = load_saved_plans(src_jsonl)
        if saved_plans:
            print(f"  [Replay] 既存 QueryPlan 読み込み: {len(saved_plans)} 件 ({src_jsonl.name})")
        else:
            print(f"  [Replay] 参照元ファイルが見つかりません ({src_jsonl}) -> Router で新規生成します")

    jobs = [
        (q, s_name)
        for q in questions
        for s_name in ROUTING_STRATEGIES.keys()
        if (q["question_id"], s_name) not in completed_keys
    ]
    total_jobs = len(questions) * len(ROUTING_STRATEGIES)
    replay_hits = sum(1 for q, s in jobs if (q["question_id"], s) in saved_plans)

    print(
        f"\n{'=' * 72}\n"
        f"実験開始: {run_tag}\n"
        f"  Workerモデル: {WORKER_CONFIG['model_name']} | 並列数: {max_concurrent_runs}\n"
        f"  総ラン数: {total_jobs} | 完了済みスキップ: {len(completed_keys)} | 今回実行: {len(jobs)}\n"
        f"  QueryPlan再利用: {replay_hits}/{len(jobs)} 件（未登録分は Router 新規生成）\n"
        f"{'=' * 72}"
    )
    if not jobs:
        print("  -> 全ラン完了済みのためスキップします。")
        return

    sem = asyncio.Semaphore(max_concurrent_runs)
    file_lock = asyncio.Lock()
    done_counter = 0
    error_counter = 0
    t_start = time.perf_counter()

    async def execute_one(q_item: Dict[str, Any], strategy_name: str) -> None:
        nonlocal done_counter, error_counter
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

                plan = saved_plans.get((qid, strategy_name))
                if plan is None:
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
                    gold_answer_aliases=q_item.get(
                        "gold_answer_aliases",
                        [str(q_item.get("gold_answer", ""))],
                    ),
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
                            f"  [{core_key}] {done_counter}/{len(jobs)} 完了 ({elapsed_min:.1f}分, Err:{error_counter}) "
                            f"| Core: {core_llm.get_usage_summary()} "
                            f"| Worker: {worker_llm.get_usage_summary()}"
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

    await asyncio.gather(*(execute_one(q, s) for q, s in jobs))

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"完了: {run_tag}（所要時間: {total_min:.1f}分 | 成功: {done_counter} | エラー: {error_counter}）")
    print(f"  Core  最終トークン: {core_llm.get_usage_summary()}")
    print(f"  Worker最終トークン: {worker_llm.get_usage_summary()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gemma 3 12B Worker スケーリング実験ランナー（既存 QueryPlan リプレイ対応）"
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
        help="ベンチマークJSONの明示指定（未指定時はデフォルト本番1,000問）",
    )
    parser.add_argument(
        "--cores",
        nargs="+",
        choices=list(CORE_PRESETS.keys()),
        default=DEFAULT_TARGET_CORES,
        help="実行対象のCoreモデルを指定（例: --cores gemma4_26b qwen38_27b）",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_RUNS,
        help="同時実行数（既定: 6。429補完時は 4 を推奨）",
    )
    parser.add_argument(
        "--no-replay",
        action="store_true",
        help="既存 QueryPlan を再利用せず Router からフル再実行する",
    )
    parser.add_argument(
        "--replay-from",
        type=str,
        default=DEFAULT_REPLAY_FROM_WORKER,
        help="QueryPlan 再利用元の Worker タグ（既定: gemma3_4b）",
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

    replay_from = None if args.no_replay else args.replay_from

    questions: List[Dict[str, Any]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    corpus = load_frozen_corpus(CORPUS_PATH)
    retriever = HybridRRFRetriever(
        documents=corpus,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        index_name=INDEX_NAME,
        batch_size=32,
        device=RETRIEVER_DEVICE,
    )

    for core_key in args.cores:
        await run_for_core_model(
            core_key=core_key,
            questions=questions,
            retriever=retriever,
            benchmark_path=benchmark_path,
            max_concurrent_runs=args.concurrency,
            replay_from_worker=replay_from,
        )


if __name__ == "__main__":
    asyncio.run(main())
