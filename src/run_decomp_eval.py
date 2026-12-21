import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from dataset_validator import validate_dataset_file
from eval_schemas import (
    BenchmarkSample,
    GeneratedPlanRecord,
    SampleEvalRecord,
)
from divide_eval import (
    STRATEGY_ORDER,
    DecompositionEvaluator,
    aggregate_cross_model_results,
)
from llm_client import StatelessLLMClient
from router import ROUTING_STRATEGIES, RoutingAgent  # ファイル名が異なる場合はここを変更


# ==========================================
# LLMクライアント初期化（環境に合わせてここだけ調整）
# ==========================================

def build_llm_client(model_name: str, temperature: float = 0.0) -> StatelessLLMClient:
    """
    ご使用の StatelessLLMClient のコンストラクタ仕様に合わせて引数を調整してください。
    （例: Ollama / OpenRouter / OpenAI の切り替えや base_url / api_key 指定など）
    """
    return StatelessLLMClient(model=model_name, temperature=temperature)


# ==========================================
# ユーティリティ
# ==========================================

def sanitize_label(model_id: str) -> str:
    """APIモデルIDを安全なディレクトリ名・表ラベルへ変換（例: 'google/gemma-3-12b-it' -> 'google_gemma-3-12b-it'）"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def load_done_ids(jsonl_path: Path) -> Set[str]:
    if not jsonl_path.exists():
        return set()
    done: Set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(json.loads(line)["sample_id"])
    return done


def append_jsonl(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


async def call_with_retry(coro_factory, max_retries: int = 2, base_delay: float = 1.5):
    """一時的なAPIエラー・構造化出力パース失敗に対する指数バックオフ付きリトライ"""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** attempt))
    assert last_err is not None
    raise last_err


# ==========================================
# Phase 1: ルーティング分割生成（1モデル × 4戦略）
# ==========================================

async def run_generation_phase(
    samples: List[BenchmarkSample],
    plans_dir: Path,
    model_label: str,
    router_llm: StatelessLLMClient,
    strategies: List[str],
    max_concurrency: int,
    max_retries: int,
) -> None:
    plans_dir.mkdir(parents=True, exist_ok=True)
    router = RoutingAgent(router_llm)
    sem = asyncio.Semaphore(max_concurrency)
    file_lock = asyncio.Lock()
    err_path = plans_dir / "errors_generation.jsonl"

    for strategy in strategies:
        out_path = plans_dir / f"plans_{strategy}.jsonl"
        done_ids = load_done_ids(out_path)
        pending = [s for s in samples if s.sample_id not in done_ids]
        print(f"[Generate] model={model_label} | strategy={strategy}: {len(done_ids)} done, {len(pending)} pending")
        if not pending:
            continue

        async def process_one(sample: BenchmarkSample) -> None:
            async with sem:
                t0 = time.perf_counter()
                try:
                    plan = await call_with_retry(
                        lambda: router.generate_plan(sample.input_query, strategy),
                        max_retries=max_retries,
                    )
                    rec = GeneratedPlanRecord(
                        sample_id=sample.sample_id,
                        model_name=model_label,
                        strategy_name=strategy,
                        input_query=sample.input_query,
                        generated_plan=plan,
                        latency_sec=round(time.perf_counter() - t0, 4),
                    )
                    async with file_lock:
                        append_jsonl(out_path, rec.model_dump_json())
                except Exception as e:
                    err_obj = {
                        "phase": "generate",
                        "model_name": model_label,
                        "strategy": strategy,
                        "sample_id": sample.sample_id,
                        "error": f"{type(e).__name__}: {e}",
                    }
                    async with file_lock:
                        append_jsonl(err_path, json.dumps(err_obj, ensure_ascii=False))
                    print(f"  [ERROR] gen {model_label}/{strategy}/{sample.sample_id}: {e}")

        await asyncio.gather(*(process_one(s) for s in pending))


# ==========================================
# Phase 2: Judgeアライメント ＋ F1/過剰分割評価（1モデル）
# ==========================================

async def run_evaluation_phase(
    samples: List[BenchmarkSample],
    plans_dir: Path,
    eval_dir: Path,
    model_label: str,
    judge_llm: StatelessLLMClient,
    strategies: List[str],
    max_concurrency: int,
    max_retries: int,
) -> List[SampleEvalRecord]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    sample_map = {s.sample_id: s for s in samples}
    evaluator = DecompositionEvaluator(judge_llm)
    sem = asyncio.Semaphore(max_concurrency)
    file_lock = asyncio.Lock()
    err_path = eval_dir / "errors_evaluation.jsonl"

    model_records: List[SampleEvalRecord] = []

    for strategy in strategies:
        plan_path = plans_dir / f"plans_{strategy}.jsonl"
        if not plan_path.exists():
            print(f"[Evaluate] SKIP {model_label}/{strategy}: {plan_path} not found")
            continue

        eval_out_path = eval_dir / f"eval_{strategy}.jsonl"
        existing: Dict[str, SampleEvalRecord] = {}
        if eval_out_path.exists():
            for line in eval_out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = SampleEvalRecord.model_validate_json(line)
                    existing[rec.sample_id] = rec

        plan_records = [
            GeneratedPlanRecord.model_validate_json(line)
            for line in plan_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pending = [
            p for p in plan_records
            if p.sample_id not in existing and p.sample_id in sample_map
        ]
        print(f"[Evaluate] model={model_label} | strategy={strategy}: {len(existing)} done, {len(pending)} pending")

        async def eval_one(prec: GeneratedPlanRecord) -> None:
            async with sem:
                try:
                    rec = await call_with_retry(
                        lambda: evaluator.evaluate_one(
                            sample=sample_map[prec.sample_id],
                            model_name=model_label,
                            strategy_name=strategy,
                            predicted_plan=prec.generated_plan,
                        ),
                        max_retries=max_retries,
                    )
                    async with file_lock:
                        append_jsonl(eval_out_path, rec.model_dump_json())
                        existing[rec.sample_id] = rec
                except Exception as e:
                    err_obj = {
                        "phase": "evaluate",
                        "model_name": model_label,
                        "strategy": strategy,
                        "sample_id": prec.sample_id,
                        "error": f"{type(e).__name__}: {e}",
                    }
                    async with file_lock:
                        append_jsonl(err_path, json.dumps(err_obj, ensure_ascii=False))
                    print(f"  [ERROR] eval {model_label}/{strategy}/{prec.sample_id}: {e}")

        if pending:
            await asyncio.gather(*(eval_one(p) for p in pending))

        ordered = [existing[s.sample_id] for s in samples if s.sample_id in existing]
        model_records.extend(ordered)

    if not model_records:
        raise RuntimeError(f"モデル '{model_label}' の評価済みレコードが0件です。")

    # 単一モデル用のレポート・CSV・ケーススタディ候補を保存
    single_matrix = DecompositionEvaluator.build_model_strategy_matrix(model_records)
    (eval_dir / "report.md").write_text(
        DecompositionEvaluator.format_cross_tab_markdown(single_matrix),
        encoding="utf-8",
    )
    DecompositionEvaluator.export_scores_csv(model_records, eval_dir / "scores.csv")
    (eval_dir / "case_studies.json").write_text(
        json.dumps(
            DecompositionEvaluator.extract_case_studies(model_records, model_name=model_label),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return model_records


# ==========================================
# Phase 3: 複数モデルの横断クロス集計（cross_tab_report.md）
# ==========================================

def run_cross_model_aggregation(
    out_root: Path,
    include_models: Optional[List[str]] = None,
) -> Path:
    """
    out_root/<model_label>/eval/eval_*.jsonl を横断的に収集し、
    out_root/cross_model/ 配下に cross_tab_report.md・JSON・統合CSVを出力する。
    """
    if include_models:
        eval_files: List[Path] = []
        for m in include_models:
            eval_files.extend(sorted((out_root / m / "eval").glob("eval_*.jsonl")))
    else:
        eval_files = sorted(
            p for p in out_root.glob("*/eval/eval_*.jsonl")
            if p.parent.parent.name != "cross_model"
        )

    if not eval_files:
        raise FileNotFoundError(f"集計対象の eval_*.jsonl が見つかりません: {out_root}")

    cross_dir = out_root / "cross_model"
    report_md = aggregate_cross_model_results(eval_files, cross_dir)
    report_path = cross_dir / "cross_tab_report.md"

    print("\n" + "=" * 60)
    print(f"[Cross-Model Report Updated] -> {report_path}")
    print("=" * 60)
    print(report_md)
    return report_path


# ==========================================
# CLI エントリポイント
# ==========================================

async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run query decomposition generation, Llama-Judge F1 evaluation, and cross-model cross-tabulation."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "generate", "evaluate", "aggregate"],
        default="all",
        help="all: 生成->評価->横断集計 / generate: 生成のみ / evaluate: 評価->横断集計 / aggregate: 横断集計のみ",
    )
    parser.add_argument("--dataset", type=Path, help="ベンチマークJSONLパス（aggregate以外で必須）")
    parser.add_argument("--out-root", type=Path, default=Path("outputs"), help="出力ルートディレクトリ")
    parser.add_argument("--router-model", type=str, help="ルーティング対象モデルID（generate/allで必須）")
    parser.add_argument(
        "--model-label",
        type=str,
        default=None,
        help="出力フォルダおよび比較表でのモデル表示名（未指定時は --router-model を整形して使用）",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="アライメント専用JudgeモデルID（evaluate/allで必須。例: meta-llama/llama-3.3-70b-instruct）",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(STRATEGY_ORDER),
        choices=list(ROUTING_STRATEGIES.keys()),
        help="実行対象の分割戦略（デフォルトは4戦略すべて）",
    )
    parser.add_argument(
        "--aggregate-models",
        nargs="+",
        default=None,
        help="クロス集計に含める model-label を限定したい場合に指定（未指定時は out-root 内の全モデル）",
    )
    parser.add_argument("--concurrency", type=int, default=5, help="非同期の同時実行数（Ollamaローカル時は1〜2推奨）")
    parser.add_argument("--retries", type=int, default=2, help="API/パース失敗時の最大リトライ回数")
    parser.add_argument("--limit", type=int, default=None, help="先頭N問だけ試すスモークテスト用オプション")
    args = parser.parse_args()

    # aggregate のみの場合は LLM 初期化もデータセット検証もスキップして即集計
    if args.mode == "aggregate":
        run_cross_model_aggregation(args.out_root, args.aggregate_models)
        return

    # 必須引数チェック
    if not args.dataset:
        parser.error("--dataset is required unless --mode aggregate")
    if args.mode in ("all", "generate") and not args.router_model:
        parser.error("--router-model is required for --mode all / generate")
    if args.mode in ("all", "evaluate") and not args.judge_model:
        parser.error("--judge-model is required for --mode all / evaluate")

    model_label = args.model_label or (sanitize_label(args.router_model) if args.router_model else None)
    if not model_label:
        parser.error("Specify either --model-label or --router-model")

    # データセット読み込み＆静的バリデーション
    samples, errs = validate_dataset_file(args.dataset)
    if errs:
        raise ValueError(f"Dataset validation failed ({len(errs)} errors):\n" + "\n".join(errs[:10]))
    if args.limit is not None:
        samples = samples[: args.limit]
    print(f"Loaded & validated {len(samples)} samples from {args.dataset}")

    model_dir = args.out_root / model_label
    plans_dir = model_dir / "plans"
    eval_dir = model_dir / "eval"

    # Phase 1: 生成
    if args.mode in ("all", "generate"):
        router_llm = build_llm_client(args.router_model, temperature=0.0)
        await run_generation_phase(
            samples=samples,
            plans_dir=plans_dir,
            model_label=model_label,
            router_llm=router_llm,
            strategies=args.strategies,
            max_concurrency=args.concurrency,
            max_retries=args.retries,
        )

    # Phase 2: 評価 ＋ Phase 3: 複数モデル横断クロス集計の自動更新
    if args.mode in ("all", "evaluate"):
        judge_llm = build_llm_client(args.judge_model, temperature=0.0)
        await run_evaluation_phase(
            samples=samples,
            plans_dir=plans_dir,
            eval_dir=eval_dir,
            model_label=model_label,
            judge_llm=judge_llm,
            strategies=args.strategies,
            max_concurrency=args.concurrency,
            max_retries=args.retries,
        )
        run_cross_model_aggregation(args.out_root, args.aggregate_models)


if __name__ == "__main__":
    asyncio.run(main())
