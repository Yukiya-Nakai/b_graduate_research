from collections import Counter
from pathlib import Path
from typing import List, Tuple

import networkx as nx

from eval_schemas import BenchmarkSample


def validate_sample(sample: BenchmarkSample) -> List[str]:
    """1サンプル分のメタデータ整合性と5つのchallenge_type設計ルールを検証し、エラー一覧を返す"""
    errors: List[str] = []
    sid = sample.sample_id
    c = sample.eval_constraints

    # 1. input_query / required_outcomes の基本チェック
    if not sample.input_query.strip():
        errors.append(f"[{sid}] input_query が空です")

    req_ids = [r.req_id for r in c.required_outcomes]
    if not req_ids:
        errors.append(f"[{sid}] required_outcomes が空です")
        return errors
    if len(req_ids) != len(set(req_ids)):
        errors.append(f"[{sid}] required_outcomes に重複した req_id があります")
    for r in c.required_outcomes:
        if not r.description.strip():
            errors.append(f"[{sid}] req_id '{r.req_id}' の description が空です")
    req_set = set(req_ids)

    # 2. ideal_task_count_range の妥当性チェック
    min_t, max_t = c.ideal_task_count_range
    if min_t < 1 or min_t > max_t:
        errors.append(f"[{sid}] ideal_task_count_range が不正です: {c.ideal_task_count_range}")

    # 3. mandatory_ordering のDAG検証
    g_req = nx.DiGraph()
    g_req.add_nodes_from(req_set)
    for order in c.mandatory_ordering:
        if order.before not in req_set or order.after not in req_set:
            errors.append(
                f"[{sid}] mandatory_ordering に未定義の req_id があります: "
                f"{order.before} -> {order.after}"
            )
        elif order.before == order.after:
            errors.append(f"[{sid}] mandatory_ordering に自己依存があります: {order.before}")
        else:
            g_req.add_edge(order.before, order.after)

    if not nx.is_directed_acyclic_graph(g_req):
        errors.append(f"[{sid}] mandatory_ordering に循環参照（Cycle）が存在します")
        return errors

    # 4. mandatory_ordering（推移閉包）と parallelizable_pairs の矛盾チェック
    tc_edges = set(nx.transitive_closure(g_req).edges())
    seen_pairs = set()
    for r1, r2 in c.parallelizable_pairs:
        if r1 not in req_set or r2 not in req_set:
            errors.append(f"[{sid}] parallelizable_pairs に未定義の req_id があります: ({r1}, {r2})")
        elif r1 == r2:
            errors.append(f"[{sid}] parallelizable_pairs に同一 req_id が指定されています: ({r1}, {r2})")
        elif (r1, r2) in tc_edges or (r2, r1) in tc_edges:
            errors.append(
                f"[{sid}] ({r1}, {r2}) が mandatory_ordering の推移閉包と "
                f"parallelizable_pairs で矛盾しています"
            )
        else:
            norm_pair = tuple(sorted((r1, r2)))
            if norm_pair in seen_pairs:
                errors.append(f"[{sid}] parallelizable_pairs に重複ペアがあります: ({r1}, {r2})")
            seen_pairs.add(norm_pair)

    # 5. reference_plan 自体のDAG検証とクリティカルパス・タスク数整合性チェック
    ref_tasks = sample.reference_plan.tasks
    if not ref_tasks:
        errors.append(f"[{sid}] reference_plan.tasks が空です")
    else:
        ref_ids = [t.task_id for t in ref_tasks]
        if len(ref_ids) != len(set(ref_ids)):
            errors.append(f"[{sid}] reference_plan に重複する task_id があります")
        ref_id_set = set(ref_ids)

        g_ref = nx.DiGraph()
        g_ref.add_nodes_from(ref_id_set)
        for t in ref_tasks:
            for dep in t.dependencies:
                if dep == t.task_id:
                    errors.append(f"[{sid}] reference_plan に自己依存があります: {t.task_id}")
                elif dep not in ref_id_set:
                    errors.append(
                        f"[{sid}] reference_plan に未定義の依存先があります: {t.task_id} -> {dep}"
                    )
                else:
                    g_ref.add_edge(dep, t.task_id)

        if not nx.is_directed_acyclic_graph(g_ref):
            errors.append(f"[{sid}] reference_plan に循環参照（Cycle）があります")
        else:
            ref_cp = nx.dag_longest_path_length(g_ref) + 1
            if ref_cp != c.ideal_critical_path_length:
                errors.append(
                    f"[{sid}] reference_plan のクリティカルパス長({ref_cp})と "
                    f"ideal_critical_path_length({c.ideal_critical_path_length}) が不一致です"
                )
            if not (min_t <= len(ref_tasks) <= max_t):
                errors.append(
                    f"[{sid}] reference_plan のタスク数({len(ref_tasks)})が "
                    f"ideal_task_count_range({c.ideal_task_count_range}) の範囲外です"
                )

    # 6. challenge_type ごとの構造ルール検証
    ctype = sample.challenge_type
    if ctype == "atomic_no_split":
        if len(c.required_outcomes) != 1:
            errors.append(f"[{sid}] atomic_no_split は required_outcomes が1件である必要があります")
        if c.mandatory_ordering or c.parallelizable_pairs:
            errors.append(f"[{sid}] atomic_no_split に順序制約または並列ペアが設定されています")
        if c.ideal_task_count_range != (1, 1) or c.ideal_critical_path_length != 1:
            errors.append(
                f"[{sid}] atomic_no_split は ideal_task_count_range=(1, 1), "
                f"ideal_critical_path_length=1 である必要があります"
            )
    elif ctype == "implicit_parallel":
        if not any(r.is_implicit for r in c.required_outcomes):
            errors.append(f"[{sid}] implicit_parallel には最低1件の is_implicit=True が必要です")
        if c.mandatory_ordering:
            errors.append(f"[{sid}] implicit_parallel に mandatory_ordering が設定されています")
        if not c.parallelizable_pairs:
            errors.append(f"[{sid}] implicit_parallel に parallelizable_pairs が未設定です")
        if c.ideal_critical_path_length != 1:
            errors.append(f"[{sid}] implicit_parallel は ideal_critical_path_length=1 である必要があります")
    elif ctype in ("asymmetric_serial", "order_inverted_dag"):
        if not c.mandatory_ordering:
            errors.append(f"[{sid}] {ctype} には mandatory_ordering が必要です")
        if c.ideal_critical_path_length < 2:
            errors.append(f"[{sid}] {ctype} は ideal_critical_path_length >= 2 である必要があります")
    elif ctype == "hybrid_diamond_dag":
        if not c.mandatory_ordering or not c.parallelizable_pairs:
            errors.append(
                f"[{sid}] hybrid_diamond_dag には mandatory_ordering と "
                f"parallelizable_pairs の両方が必要です"
            )
        if c.ideal_critical_path_length < 2:
            errors.append(f"[{sid}] hybrid_diamond_dag は ideal_critical_path_length >= 2 である必要があります")

    return errors


def validate_dataset_file(dataset_path: Path) -> Tuple[List[BenchmarkSample], List[str]]:
    """JSONLファイル全体を読み込み、全件バリデーション結果を返す"""
    if not dataset_path.exists():
        return [], [f"[Global] ファイルが見つかりません: {dataset_path}"]

    samples: List[BenchmarkSample] = []
    errors: List[str] = []

    for lineno, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            sample = BenchmarkSample.model_validate_json(line)
            samples.append(sample)
            errors.extend(validate_sample(sample))
        except Exception as e:
            errors.append(f"[Line {lineno}] JSON/スキーマ解析エラー: {e}")

    # sample_id 重複チェック
    id_counts = Counter(s.sample_id for s in samples)
    for sid, cnt in id_counts.items():
        if cnt > 1:
            errors.append(f"[Global] sample_id '{sid}' が {cnt} 回重複しています")

    return samples, errors


def print_distribution_matrix(samples: List[BenchmarkSample]) -> None:
    """Domain × ChallengeType の5×5分布マトリクスを見やすく表示する"""
    domains = [
        "science_tech",
        "history_culture",
        "law_economics",
        "life_decision",
        "entertainment_news",
    ]
    ctypes = [
        "implicit_parallel",
        "asymmetric_serial",
        "order_inverted_dag",
        "hybrid_diamond_dag",
        "atomic_no_split",
    ]
    dist = Counter((s.domain, s.challenge_type) for s in samples)

    col_w = 18
    header = f"{'Domain':20s} | " + " | ".join(f"{ct[:col_w]:>{col_w}s}" for ct in ctypes) + " | Total"
    print("\n--- Domain × ChallengeType Matrix ---")
    print(header)
    print("-" * len(header))
    for dom in domains:
        row_counts = [dist[(dom, ct)] for ct in ctypes]
        row_str = " | ".join(f"{cnt:{col_w}d}" for cnt in row_counts)
        print(f"{dom:20s} | {row_str} | {sum(row_counts):5d}")
    print("-" * len(header))
    col_totals = [sum(dist[(dom, ct)] for dom in domains) for ct in ctypes]
    tot_str = " | ".join(f"{cnt:{col_w}d}" for cnt in col_totals)
    print(f"{'Total':20s} | {tot_str} | {len(samples):5d}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python dataset_validator.py <dataset.jsonl>")
        sys.exit(1)

    path = Path(sys.argv[1])
    samples, errs = validate_dataset_file(path)
    print(f"Loaded {len(samples)} samples from {path}")
    print_distribution_matrix(samples)

    if errs:
        print(f"\n[FAILED] {len(errs)} validation errors found:")
        for err in errs:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\n[PASSED] All samples passed validation!")
