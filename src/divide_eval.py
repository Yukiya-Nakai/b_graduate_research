import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from eval_schemas import (
    BenchmarkSample,
    ModelStrategySummary,
    PlanAlignmentOutput,
    SampleEvalMetrics,
    SampleEvalRecord,
    TaskAlignment,
)
from llm_client import StatelessLLMClient
from schemas import QueryPlan

# 2x2 要因配置の標準表示順
STRATEGY_ORDER: List[str] = [
    "mechanical_parallel",
    "mechanical_serial",
    "goal_parallel",
    "goal_serial",
]

# 英語データセット対応・厳格アライメント専用プロンプト（採点はさせず 0/1 対応付けのみ）
ALIGNMENT_SYSTEM_PROMPT = """You are a strict semantic alignment judge for evaluating multi-agent query decomposition plans.
Map each subtask in "Predicted Tasks" to the exact `req_id`(s) in "Required Outcomes" that the subtask substantively targets.

[Strict Alignment Rules]
1. Match a subtask to a `req_id` ONLY when its `sub_query` and `expected_outcome` clearly target the specific underlying information requirement in that `req_id`'s description—even if phrased differently.
2. Do NOT grant a match for shallow surface copying or vague restatements of the original user query that fail to identify the concrete intermediate factor required by an implicit `req_id`.
   - Example (NO match): Required Outcome asks for "the memory-bandwidth bottleneck of autoregressive LLM decoding", while the subtask merely asks "on-premise LLM inference GPU setup" -> assign `[]`.
   - Example (MATCH): Required Outcome asks for "the orbital distance of the location identified in R1", and the subtask asks "Find the distance from Earth to the Sun-Earth L2 point" (or "Find the distance from Earth to the orbit identified in T1") -> match that `req_id`.
3. Required Outcomes use non-leaking slot placeholders (e.g., "identified in R1"). Whether a subtask uses a slot reference or proactively names the concrete entity from prior knowledge, match it if the information target is identical (missing dependencies are penalized separately by graph Edge F1).
4. A single subtask may match multiple `req_id`s if it explicitly attempts to retrieve all of them in one step.
5. Output exactly one entry for every `task_id` in Predicted Tasks. Never invent undefined `req_id`s."""


class DecompositionEvaluator:
    def __init__(self, judge_llm_client: StatelessLLMClient):
        """
        Args:
            judge_llm_client: アライメント専用LLMクライアント
                （全モデル比較で同一の別ファミリー上位モデル・temperature=0 に固定推奨）
        """
        self.judge_llm = judge_llm_client

    async def align_plan(
        self,
        sample: BenchmarkSample,
        predicted_plan: QueryPlan,
    ) -> PlanAlignmentOutput:
        """
        予測 QueryPlan の各 SubTask を required_outcomes に意味対応付けする。
        注意: author_verification_note はリーク防止のため絶対にプロンプトに含めない。
        """
        req_lines = [
            f"- {r.req_id} (implicit={r.is_implicit}): {r.description}"
            for r in sample.eval_constraints.required_outcomes
        ]
        task_lines = [
            f"- {t.task_id}:\n"
            f"    sub_query: {t.sub_query}\n"
            f"    dependencies: {t.dependencies}\n"
            f"    expected_outcome: {t.expected_outcome}"
            for t in predicted_plan.tasks
        ]

        user_prompt = (
            f"[Original User Query]\n{sample.input_query}\n\n"
            f"[Required Outcomes]\n" + "\n".join(req_lines) + "\n\n"
            f"[Predicted Tasks]\n" + "\n".join(task_lines)
        )

        raw = await self.judge_llm.call_structured(
            system_prompt=ALIGNMENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=PlanAlignmentOutput,
        )

        valid_req_ids = {r.req_id for r in sample.eval_constraints.required_outcomes}
        pred_task_ids = [t.task_id for t in predicted_plan.tasks]
        by_tid: Dict[str, TaskAlignment] = {}

        for item in raw.alignments:
            if item.task_id in pred_task_ids and item.task_id not in by_tid:
                cleaned = [rid for rid in dict.fromkeys(item.matched_req_ids) if rid in valid_req_ids]
                by_tid[item.task_id] = TaskAlignment(
                    task_id=item.task_id,
                    matched_req_ids=cleaned,
                    rationale=item.rationale,
                )

        completed = [
            by_tid.get(
                tid,
                TaskAlignment(task_id=tid, matched_req_ids=[], rationale="Omitted by judge; defaulted to empty."),
            )
            for tid in pred_task_ids
        ]
        return PlanAlignmentOutput(alignments=completed)

    @staticmethod
    def _build_and_validate_dag(plan: QueryPlan) -> Tuple[nx.DiGraph, bool, List[str]]:
        errors: List[str] = []
        g = nx.DiGraph()
        task_ids = [t.task_id for t in plan.tasks]

        if not task_ids:
            return g, False, ["No tasks generated"]
        if len(task_ids) != len(set(task_ids)):
            errors.append("Duplicate task_id detected")

        valid_ids = set(task_ids)
        g.add_nodes_from(valid_ids)
        for task in plan.tasks:
            for dep in task.dependencies:
                if dep == task.task_id:
                    errors.append(f"Self-dependency on {task.task_id}")
                elif dep not in valid_ids:
                    errors.append(f"Undefined dependency {task.task_id} -> {dep}")
                else:
                    g.add_edge(dep, task.task_id)

        if not nx.is_directed_acyclic_graph(g):
            errors.append("Cycle detected in task dependencies")

        return g, (len(errors) == 0), errors

    @staticmethod
    def _f1(precision: float, recall: float) -> float:
        return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    def compute_metrics(
        self,
        sample: BenchmarkSample,
        predicted_plan: QueryPlan,
        alignment: PlanAlignmentOutput,
    ) -> SampleEvalMetrics:
        """Outcome F1・Edge F1・過剰分割率を決定論的に算出する"""
        constraints = sample.eval_constraints
        g_pred, dag_valid, dag_errors = self._build_and_validate_dag(predicted_plan)

        pred_task_count = len(predicted_plan.tasks)
        _, max_tasks = constraints.ideal_task_count_range
        is_over_decomposed = pred_task_count > max_tasks

        # ------------------------------------------
        # 1. Outcome Precision / Recall / F1
        # ------------------------------------------
        gold_req_ids: Set[str] = {r.req_id for r in constraints.required_outcomes}
        implicit_req_ids: Set[str] = {r.req_id for r in constraints.required_outcomes if r.is_implicit}

        task_to_reqs: Dict[str, Set[str]] = defaultdict(set)
        req_to_tasks: Dict[str, Set[str]] = defaultdict(set)
        for item in alignment.alignments:
            for rid in item.matched_req_ids:
                task_to_reqs[item.task_id].add(rid)
                req_to_tasks[rid].add(item.task_id)

        covered_reqs: Set[str] = set(req_to_tasks.keys()) & gold_req_ids
        effective_tasks = sum(1 for t in predicted_plan.tasks if task_to_reqs.get(t.task_id))

        outcome_recall = len(covered_reqs) / len(gold_req_ids) if gold_req_ids else 1.0
        # 無関係タスク・同一原子要件の重複分割の双方を減点
        outcome_precision = (
            min(len(covered_reqs), effective_tasks) / pred_task_count
            if pred_task_count > 0
            else 0.0
        )
        outcome_f1 = self._f1(outcome_precision, outcome_recall)

        implicit_recall: Optional[float] = (
            len(covered_reqs & implicit_req_ids) / len(implicit_req_ids)
            if implicit_req_ids
            else None
        )

        # ------------------------------------------
        # 2. Edge Precision / Recall / F1（推移閉包ベース）
        # ------------------------------------------
        g_gold_req = nx.DiGraph()
        g_gold_req.add_nodes_from(gold_req_ids)
        for o in constraints.mandatory_ordering:
            g_gold_req.add_edge(o.before, o.after)
        gold_edges_tc: Set[Tuple[str, str]] = set(nx.transitive_closure(g_gold_req).edges())

        if not dag_valid or pred_task_count == 0:
            edge_precision = edge_recall = edge_f1 = 0.0
        else:
            pred_edges_tc: Set[Tuple[str, str]] = set()
            for u, v in nx.transitive_closure(g_pred).edges():
                for r_before in task_to_reqs.get(u, set()):
                    for r_after in task_to_reqs.get(v, set()):
                        if r_before != r_after:
                            pred_edges_tc.add((r_before, r_after))

            if not gold_edges_tc:
                # 並列・分割不要問題：不要な直列エッジが1本でもあれば Edge F1 = 0.0
                if not pred_edges_tc and covered_reqs:
                    edge_precision = edge_recall = edge_f1 = 1.0
                else:
                    edge_precision = 0.0
                    edge_recall = 1.0 if covered_reqs else 0.0
                    edge_f1 = 0.0
            else:
                tp = len(gold_edges_tc & pred_edges_tc)
                edge_precision = tp / len(pred_edges_tc) if pred_edges_tc else 0.0
                edge_recall = tp / len(gold_edges_tc)
                edge_f1 = self._f1(edge_precision, edge_recall)

        return SampleEvalMetrics(
            dag_valid=dag_valid,
            dag_error_reasons=dag_errors,
            outcome_precision=round(outcome_precision, 4),
            outcome_recall=round(outcome_recall, 4),
            outcome_f1=round(outcome_f1, 4),
            implicit_outcome_recall=round(implicit_recall, 4) if implicit_recall is not None else None,
            edge_precision=round(edge_precision, 4),
            edge_recall=round(edge_recall, 4),
            edge_f1=round(edge_f1, 4),
            pred_task_count=pred_task_count,
            is_over_decomposed=is_over_decomposed,
        )

    async def evaluate_one(
        self,
        sample: BenchmarkSample,
        model_name: str,
        strategy_name: str,
        predicted_plan: QueryPlan,
    ) -> SampleEvalRecord:
        alignment = await self.align_plan(sample, predicted_plan)
        metrics = self.compute_metrics(sample, predicted_plan, alignment)
        return SampleEvalRecord(
            sample_id=sample.sample_id,
            model_name=model_name,
            strategy_name=strategy_name,
            domain=sample.domain,
            challenge_type=sample.challenge_type,
            generated_plan=predicted_plan,
            alignment=alignment,
            metrics=metrics,
        )

    # ==========================================
    # 指向性（4戦略）× モデル別 集計・レポート機能
    # ==========================================

    @staticmethod
    def _mean(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    @classmethod
    def summarize_group(cls, records: List[SampleEvalRecord]) -> ModelStrategySummary:
        """1モデル × 1戦略のレコード群を集計する"""
        if not records:
            raise ValueError("Empty records passed to summarize_group")

        implicit_vals = [
            r.metrics.implicit_outcome_recall
            for r in records
            if r.metrics.implicit_outcome_recall is not None
        ]
        atomic_recs = [r for r in records if r.challenge_type == "atomic_no_split"]

        by_ctype: Dict[str, List[SampleEvalRecord]] = defaultdict(list)
        for r in records:
            by_ctype[r.challenge_type].append(r)

        ctype_summary = {
            ct: {
                "count": float(len(grp)),
                "outcome_f1": cls._mean([x.metrics.outcome_f1 for x in grp]),
                "edge_f1": cls._mean([x.metrics.edge_f1 for x in grp]),
                "over_decomp_rate": cls._mean([1.0 if x.metrics.is_over_decomposed else 0.0 for x in grp]),
            }
            for ct, grp in sorted(by_ctype.items())
        }

        return ModelStrategySummary(
            model_name=records[0].model_name,
            strategy_name=records[0].strategy_name,
            num_samples=len(records),
            dag_valid_rate=cls._mean([1.0 if r.metrics.dag_valid else 0.0 for r in records]),
            outcome_precision=cls._mean([r.metrics.outcome_precision for r in records]),
            outcome_recall=cls._mean([r.metrics.outcome_recall for r in records]),
            outcome_f1=cls._mean([r.metrics.outcome_f1 for r in records]),
            implicit_outcome_recall=cls._mean(implicit_vals),
            edge_precision=cls._mean([r.metrics.edge_precision for r in records]),
            edge_recall=cls._mean([r.metrics.edge_recall for r in records]),
            edge_f1=cls._mean([r.metrics.edge_f1 for r in records]),
            over_decomposition_rate=cls._mean(
                [1.0 if r.metrics.is_over_decomposed else 0.0 for r in records]
            ),
            atomic_over_decomposition_rate=cls._mean(
                [1.0 if r.metrics.is_over_decomposed else 0.0 for r in atomic_recs]
            ),
            avg_task_count=cls._mean([float(r.metrics.pred_task_count) for r in records]),
            by_challenge_type=ctype_summary,
        )

    @classmethod
    def build_model_strategy_matrix(
        cls,
        all_records: List[SampleEvalRecord],
    ) -> Dict[str, Dict[str, ModelStrategySummary]]:
        """全レコードを model_name -> strategy_name の2次元辞書に集計する"""
        grouped: Dict[Tuple[str, str], List[SampleEvalRecord]] = defaultdict(list)
        for rec in all_records:
            grouped[(rec.model_name, rec.strategy_name)].append(rec)

        matrix: Dict[str, Dict[str, ModelStrategySummary]] = defaultdict(dict)
        for (mname, sname), recs in grouped.items():
            matrix[mname][sname] = cls.summarize_group(recs)
        return dict(matrix)

    @classmethod
    def format_cross_tab_markdown(
        cls,
        matrix: Dict[str, Dict[str, ModelStrategySummary]],
    ) -> str:
        """指向性（4戦略）× モデル別のクロス集計Markdownレポートを生成する"""
        models = sorted(matrix.keys())
        present_strategies = [
            s for s in STRATEGY_ORDER if any(s in matrix[m] for m in models)
        ] + sorted(
            {s for m in models for s in matrix[m] if s not in STRATEGY_ORDER}
        )

        lines: List[str] = ["# Decomposition Evaluation: Strategy × Model Cross-Tab", ""]

        # 1. ピボット表（モデル × 4戦略）を主要3指標それぞれ出力
        pivot_specs = [
            ("Outcome F1 (Model × Strategy)", "outcome_f1"),
            ("Edge F1 (Model × Strategy)", "edge_f1"),
            ("Over-Decomposition Rate - Overall (Model × Strategy)", "over_decomposition_rate"),
            ("Over-Decomposition Rate - Atomic Only (Model × Strategy)", "atomic_over_decomposition_rate"),
        ]
        for title, attr in pivot_specs:
            lines.append(f"## {title}")
            lines.append("")
            lines.append("| Model | " + " | ".join(f"`{s}`" for s in present_strategies) + " |")
            lines.append("| :--- | " + " | ".join([":---:"] * len(present_strategies)) + " |")
            for m in models:
                cells = [
                    f"{getattr(matrix[m][s], attr):.3f}" if s in matrix[m] else "-"
                    for s in present_strategies
                ]
                lines.append(f"| **{m}** | " + " | ".join(cells) + " |")
            lines.append("")

        # 2. 詳細一覧表（モデル × 戦略 の全指標）
        lines.extend([
            "## Detailed Breakdown (Model × Strategy)",
            "",
            "| Model | Strategy | N | DAG Valid | Outcome P | Outcome R | **Outcome F1** | Implicit R | Edge P | Edge R | **Edge F1** | Over-Decomp | Atomic Over-Decomp | Avg Tasks |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m in models:
            for s in present_strategies:
                if s not in matrix[m]:
                    continue
                x = matrix[m][s]
                lines.append(
                    f"| {m} | `{s}` | {x.num_samples} | {x.dag_valid_rate:.3f} | "
                    f"{x.outcome_precision:.3f} | {x.outcome_recall:.3f} | **{x.outcome_f1:.3f}** | "
                    f"{x.implicit_outcome_recall:.3f} | {x.edge_precision:.3f} | {x.edge_recall:.3f} | "
                    f"**{x.edge_f1:.3f}** | {x.over_decomposition_rate:.3f} | "
                    f"{x.atomic_over_decomposition_rate:.3f} | {x.avg_task_count:.2f} |"
                )
        lines.append("")

        # 3. Challenge Type別（Outcome F1 / Edge F1）
        ctypes = sorted(
            {
                ct
                for m in models
                for s in matrix[m].values()
                for ct in s.by_challenge_type.keys()
            }
        )
        if ctypes:
            lines.extend([
                "## Challenge-Type Breakdown (Outcome F1 / Edge F1)",
                "",
                "| Model | Strategy | " + " | ".join(ctypes) + " |",
                "| :--- | :--- | " + " | ".join([":---:"] * len(ctypes)) + " |",
            ])
            for m in models:
                for s in present_strategies:
                    if s not in matrix[m]:
                        continue
                    x = matrix[m][s]
                    cells = []
                    for ct in ctypes:
                        d = x.by_challenge_type.get(ct)
                        cells.append(f"{d['outcome_f1']:.2f} / {d['edge_f1']:.2f}" if d else "-")
                    lines.append(f"| {m} | `{s}` | " + " | ".join(cells) + " |")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def export_scores_csv(all_records: List[SampleEvalRecord], csv_path: Path) -> None:
        """Wilcoxon検定・グラフ作成用のフラットCSV（全モデル・全戦略統合）を出力する"""
        fieldnames = [
            "model_name",
            "strategy_name",
            "sample_id",
            "domain",
            "challenge_type",
            "dag_valid",
            "outcome_precision",
            "outcome_recall",
            "outcome_f1",
            "implicit_outcome_recall",
            "edge_precision",
            "edge_recall",
            "edge_f1",
            "pred_task_count",
            "is_over_decomposed",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_records:
                m = r.metrics
                writer.writerow({
                    "model_name": r.model_name,
                    "strategy_name": r.strategy_name,
                    "sample_id": r.sample_id,
                    "domain": r.domain,
                    "challenge_type": r.challenge_type,
                    "dag_valid": int(m.dag_valid),
                    "outcome_precision": m.outcome_precision,
                    "outcome_recall": m.outcome_recall,
                    "outcome_f1": m.outcome_f1,
                    "implicit_outcome_recall": (
                        "" if m.implicit_outcome_recall is None else m.implicit_outcome_recall
                    ),
                    "edge_precision": m.edge_precision,
                    "edge_recall": m.edge_recall,
                    "edge_f1": m.edge_f1,
                    "pred_task_count": m.pred_task_count,
                    "is_over_decomposed": int(m.is_over_decomposed),
                })

    @staticmethod
    def extract_case_studies(
        records: List[SampleEvalRecord],
        model_name: str,
        target_strategy: str = "goal_serial",
        top_k_per_type: int = 2,
    ) -> Dict[str, Dict[str, List[Dict]]]:
        """指定モデルの評価ログから、Outcome F1 / Edge F1 ベースで成功・失敗ケーススタディ候補を抽出する"""
        by_sample: Dict[str, Dict[str, SampleEvalRecord]] = defaultdict(dict)
        for rec in records:
            if rec.model_name == model_name:
                by_sample[rec.sample_id][rec.strategy_name] = rec

        def f1_avg(rec: SampleEvalRecord) -> float:
            return 0.5 * rec.metrics.outcome_f1 + 0.5 * rec.metrics.edge_f1

        def format_entry(sid: str, key_val: float, smap: Dict[str, SampleEvalRecord]) -> Dict:
            return {
                "sample_id": sid,
                "domain": smap[target_strategy].domain,
                "score_key": round(key_val, 4),
                "scores_by_strategy": {
                    s: {
                        "outcome_f1": rec.metrics.outcome_f1,
                        "edge_f1": rec.metrics.edge_f1,
                        "over_decomp": rec.metrics.is_over_decomposed,
                        "tasks": rec.metrics.pred_task_count,
                    }
                    for s, rec in smap.items()
                },
            }

        success_by_type: Dict[str, List[Tuple[float, str, Dict[str, SampleEvalRecord]]]] = defaultdict(list)
        failure_by_type: Dict[str, List[Tuple[float, str, Dict[str, SampleEvalRecord]]]] = defaultdict(list)

        for sid, smap in by_sample.items():
            if target_strategy not in smap or len(smap) < 2:
                continue
            t_rec = smap[target_strategy]
            t_score = f1_avg(t_rec)
            o_scores = [f1_avg(r) for s, r in smap.items() if s != target_strategy]
            margin = t_score - (sum(o_scores) / len(o_scores))
            ct = t_rec.challenge_type

            success_by_type[ct].append((margin, sid, smap))
            if t_score < 1.0 or t_rec.metrics.is_over_decomposed:
                failure_by_type[ct].append((t_score, sid, smap))

        out: Dict[str, Dict[str, List[Dict]]] = {"success_highlights": {}, "failure_analysis": {}}
        for ct, items in sorted(success_by_type.items()):
            items.sort(key=lambda x: x[0], reverse=True)
            out["success_highlights"][ct] = [format_entry(sid, m, sm) for m, sid, sm in items[:top_k_per_type]]
        for ct, items in sorted(failure_by_type.items()):
            items.sort(key=lambda x: x[0])
            out["failure_analysis"][ct] = [format_entry(sid, sc, sm) for sc, sid, sm in items[:top_k_per_type]]
        return out


# ==========================================
# 複数モデルの評価ログを横断統合するヘルパー
# ==========================================

def aggregate_cross_model_results(eval_jsonl_paths: List[Path], out_dir: Path) -> str:
    """
    複数モデル配下の eval_*.jsonl をまとめて読み込み、
    「指向性 × モデル別」のクロス集計レポート・JSON・CSVを一括生成する。
    例: aggregate_cross_model_results(list(Path("outputs").glob("*/eval/eval_*.jsonl")), Path("outputs/cross_model"))
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records: List[SampleEvalRecord] = []
    for path in sorted(eval_jsonl_paths):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(SampleEvalRecord.model_validate_json(line))

    if not all_records:
        raise ValueError("No SampleEvalRecord found in the specified JSONL files.")

    matrix = DecompositionEvaluator.build_model_strategy_matrix(all_records)
    report_md = DecompositionEvaluator.format_cross_tab_markdown(matrix)

    (out_dir / "cross_tab_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "cross_tab_summary.json").write_text(
        json.dumps(
            {m: {s: summ.model_dump() for s, summ in smap.items()} for m, smap in matrix.items()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    DecompositionEvaluator.export_scores_csv(all_records, out_dir / "scores_all_models.csv")
    return report_md
