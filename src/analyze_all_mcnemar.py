import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from scipy.stats import binomtest

STRATEGIES = [
    "mechanical_parallel",
    "mechanical_serial",
    "goal_parallel",
    "goal_serial",
]
STRAT_SHORT = {
    "mechanical_parallel": "mech_par",
    "mechanical_serial": "mech_ser",
    "goal_parallel": "goal_par",
    "goal_serial": "goal_ser",
}
STRAT_TINY = {
    "mechanical_parallel": "mp",
    "mechanical_serial": "ms",
    "goal_parallel": "gp",
    "goal_serial": "gs",
}
TOPOLOGIES = ["single_hop", "parallel", "serial", "hybrid_dag", "frames_hard"]
CORE_ORDER = ["gemma4_26b", "gpt61_terra", "qwen38_27b"]
CORE_LABELS = {
    "gemma4_26b": "Gemma 4 26B",
    "gpt61_terra": "GPT-6.1 Terra",
    "qwen38_27b": "Qwen 3.8 27B",
}


def normalize_answer(s: Any) -> str:
    text = str(s).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def compute_em(pred: str, aliases: List[str]) -> int:
    p = normalize_answer(pred)
    return int(any(p == normalize_answer(a) for a in aliases))


def compute_sub(pred: str, aliases: List[str]) -> int:
    p = normalize_answer(pred)
    if not p:
        return 0
    return int(any(normalize_answer(a) in p for a in aliases if normalize_answer(a)))


def compute_f1(pred: str, aliases: List[str]) -> float:
    p_toks = normalize_answer(pred).split()
    best = 0.0
    for a in aliases:
        g_toks = normalize_answer(a).split()
        if not p_toks and not g_toks:
            best = max(best, 1.0)
            continue
        if not p_toks or not g_toks:
            continue
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def extract_doc_title(doc_id: str) -> str:
    clean = re.sub(r"^DocID:\s*", "", str(doc_id).strip(), flags=re.I)
    parts = clean.split("::")
    return parts[1].lower().strip() if len(parts) >= 2 else clean.lower().strip()


def sa_sort_key(tag: str) -> Tuple[int, str]:
    m = re.search(r"k(\d+)$", tag)
    return (int(m.group(1)) if m else 9999, tag)


def sa_short_label(tag: str) -> str:
    m = re.search(r"k(\d+)$", tag)
    return f"SA(k={m.group(1)})" if m else tag


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def mcnemar_exact(vec_a: List[int], vec_b: List[int]) -> Dict[str, Any]:
    n = len(vec_a)
    a_only = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 0)
    b_only = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 1)
    both_ok = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 1)
    both_ng = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 0)
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if (a_only + b_only) > 0 else 1.0
    diff_pt = (a_only - b_only) / n * 100.0 if n > 0 else 0.0
    return {
        "n": n,
        "a_em": sum(vec_a) / n * 100.0 if n else 0.0,
        "b_em": sum(vec_b) / n * 100.0 if n else 0.0,
        "diff_pt": diff_pt,
        "a_only": a_only,
        "b_only": b_only,
        "both_ok": both_ok,
        "both_ng": both_ng,
        "p_value": p,
        "sig": sig_stars(p),
    }


def load_jsonl_records(path: Path, core_key: str, worker_tag: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            aliases = r.get("gold_answer_aliases") or [r.get("gold_answer", "")]
            final_out = r.get("final_output", {})
            pred = str(final_out.get("final_answer", ""))
            is_suff = bool(final_out.get("is_sufficient", False))
            abstain = int((not is_suff) or ("insufficient_info" in pred.lower()))

            gold_titles = list({t.lower().strip() for t in (r.get("gold_doc_titles") or []) if str(t).strip()})
            task_results = r.get("task_results") or {}
            plan_tasks = (r.get("query_plan") or {}).get("tasks") or []
            n_tasks = len(plan_tasks) if plan_tasks else len(task_results)

            ret_titles = set()
            n_succ = n_insuff = n_depfail = n_ret_calls = 0
            for tr in task_results.values():
                st = tr.get("status", "")
                if st == "SUCCESS":
                    n_succ += 1
                elif st == "INSUFFICIENT_INFO":
                    n_insuff += 1
                elif st == "DEPENDENCY_FAILED":
                    n_depfail += 1
                rdocs = tr.get("retrieved_doc_ids") or []
                if len(rdocs) > 0:
                    n_ret_calls += 1
                for did in rdocs:
                    ret_titles.add(extract_doc_title(did))

            n_gold = len(gold_titles)
            if n_gold > 0:
                hits = sum(1 for g in gold_titles if g in ret_titles)
                ret_rec = hits / n_gold
                full_gold = int(hits == n_gold)
            else:
                ret_rec = float("nan")
                full_gold = float("nan")

            rows.append(
                {
                    "worker_tag": worker_tag,
                    "core_key": core_key,
                    "model": CORE_LABELS.get(core_key, core_key),
                    "question_id": r["question_id"],
                    "topology": r.get("topology_type", ""),
                    "strategy": r["strategy_name"],
                    "n_gold": n_gold,
                    "em": compute_em(pred, aliases),
                    "f1": compute_f1(pred, aliases),
                    "sub": compute_sub(pred, aliases),
                    "abstain": abstain,
                    "ret_rec": ret_rec,
                    "full_gold": full_gold,
                    "tasks": n_tasks,
                    "ret_calls": n_ret_calls,
                    "task_succ": n_succ / n_tasks if n_tasks else 0.0,
                    "task_depfail": n_depfail / n_tasks if n_tasks else 0.0,
                    "sec": float(r.get("total_time_sec", 0.0) or 0.0),
                }
            )
    return rows


def discover_files(results_dir: Path, benchmark_prefix: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ma_rows: List[Dict[str, Any]] = []
    sa_rows: List[Dict[str, Any]] = []

    for path in sorted(results_dir.glob(f"{benchmark_prefix}__*.jsonl")):
        name = path.name
        if "_errors" in name or "_1st" in name:
            continue
        stem = path.stem
        parts = stem.split("__")
        if len(parts) < 3:
            continue
        core_key = parts[1]
        worker_tag = "__".join(parts[2:])
        if core_key not in CORE_LABELS:
            continue

        if worker_tag.startswith("single_agent"):
            sa_rows.extend(load_jsonl_records(path, core_key, worker_tag))
        elif worker_tag in ("gemma3_4b", "gemma3_12b"):
            ma_rows.extend(load_jsonl_records(path, core_key, worker_tag))

    return pd.DataFrame(ma_rows), pd.DataFrame(sa_rows)


def print_header(title: str) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)


def format_crosstab_pair(
    sub_df: pd.DataFrame,
    metric_a: str,
    metric_b: str,
    scale_a: float = 100.0,
    scale_b: float = 1.0,
    fmt_a: str = "{:5.1f}",
    fmt_b: str = "{:4.2f}",
    label_a: str = "FullGold%",
    label_b: str = "Tasks",
) -> str:
    piv_a = sub_df.pivot_table(index="topology", columns="strategy", values=metric_a, aggfunc="mean") * scale_a
    piv_b = sub_df.pivot_table(index="topology", columns="strategy", values=metric_b, aggfunc="mean") * scale_b

    cols = [s for s in STRATEGIES if s in piv_a.columns]
    topos = [t for t in TOPOLOGIES if t in piv_a.index]
    header = f"{'Topology':12s} | " + " | ".join(f"{STRAT_SHORT[s]:^15s}" for s in cols)
    sep = "-" * len(header)
    lines = [f"  ({label_a} / {label_b})", "  " + header, "  " + sep]
    for topo in topos:
        cells = []
        for s in cols:
            va = piv_a.loc[topo, s]
            vb = piv_b.loc[topo, s]
            cells.append(f"{fmt_a.format(va)} / {fmt_b.format(vb)}")
        lines.append(f"  {topo:12s} | " + " | ".join(f"{c:^15s}" for c in cells))

    ov_cells = []
    for s in cols:
        va = sub_df[sub_df["strategy"] == s][metric_a].mean() * scale_a
        vb = sub_df[sub_df["strategy"] == s][metric_b].mean() * scale_b
        ov_cells.append(f"{fmt_a.format(va)} / {fmt_b.format(vb)}")
    lines.append("  " + sep)
    lines.append(f"  {'OVERALL':12s} | " + " | ".join(f"{c:^15s}" for c in ov_cells))
    return "\n".join(lines)


def build_unified_topology_table(
    df_ma: pd.DataFrame,
    df_sa: pd.DataFrame,
    core_list: List[str],
    workers_present: List[str],
    sa_tags: List[str],
    metric: str,
    scale: float = 100.0,
) -> pd.DataFrame:
    """
    指定 Core モデル群について、行=[5トポロジー + OVERALL]、
    列=[SA(k=3), SA(k=6), ..., 4B:mp..gs, 12B:mp..gs] の集計 DataFrame を構築する。
    """
    cols_data: Dict[str, List[float]] = {}
    row_labels = TOPOLOGIES + ["OVERALL"]

    def _extract_col(sub: pd.DataFrame) -> List[float]:
        vals: List[float] = []
        for topo in TOPOLOGIES:
            st = sub[sub["topology"] == topo][metric]
            vals.append(float(st.mean() * scale) if len(st) > 0 else float("nan"))
        vals.append(float(sub[metric].mean() * scale) if len(sub) > 0 else float("nan"))
        return vals

    # Single-Agent columns (k=3, k=6, ...)
    for sa_tag in sa_tags:
        sub_sa = df_sa[(df_sa["worker_tag"] == sa_tag) & (df_sa["core_key"].isin(core_list))]
        if not sub_sa.empty:
            cols_data[sa_short_label(sa_tag)] = _extract_col(sub_sa)

    # Multi-Agent 4B & 12B columns
    for w, w_label in [("gemma3_4b", "4B"), ("gemma3_12b", "12B")]:
        if w not in workers_present:
            continue
        for strat in STRATEGIES:
            sub_ma = df_ma[
                (df_ma["worker_tag"] == w)
                & (df_ma["core_key"].isin(core_list))
                & (df_ma["strategy"] == strat)
            ]
            if not sub_ma.empty:
                cols_data[f"{w_label}:{STRAT_TINY[strat]}"] = _extract_col(sub_ma)

    return pd.DataFrame(cols_data, index=row_labels)


def format_unified_table_str(df_tab: pd.DataFrame, fmt: str = "{:6.1f}") -> str:
    cols = list(df_tab.columns)
    col_w = max(8, max((len(c) for c in cols), default=8))
    header = f"  {'Topology':12s} | " + " | ".join(f"{c:^{col_w}s}" for c in cols)
    sep = "  " + "-" * (len(header) - 2)
    lines = [header, sep]
    for idx in df_tab.index:
        if idx == "OVERALL":
            lines.append(sep)
        cells = []
        for c in cols:
            v = df_tab.loc[idx, c]
            cells.append(f"{fmt.format(v):^{col_w}s}" if pd.notna(v) else f"{'---':^{col_w}s}")
        lines.append(f"  {str(idx):12s} | " + " | ".join(cells))
    return "\n".join(lines)


def run_analysis(results_dir: Path, benchmark_prefix: str, out_dir: Path) -> None:
    df_ma, df_sa = discover_files(results_dir, benchmark_prefix)
    if df_ma.empty and df_sa.empty:
        print(f"[Error] 対象ファイルが見つかりません: {results_dir}/{benchmark_prefix}__*.jsonl")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    workers_present = [
        w for w in ["gemma3_4b", "gemma3_12b"] if not df_ma.empty and w in df_ma["worker_tag"].unique()
    ]
    sa_tags = sorted(df_sa["worker_tag"].unique(), key=sa_sort_key) if not df_sa.empty else []

    # ------------------------------------------------------------------
    # [1] Overall Summary (4B & 12B) with FullGold% and RetCalls
    # ------------------------------------------------------------------
    overall_csv_rows: List[pd.DataFrame] = []
    if not df_ma.empty:
        print_header("[1] 総合スコア比較（4B / 12B 各モデル×4方針 & 3モデル平均 / FullGold%・RetCalls込み）")
        for w in workers_present:
            sub = df_ma[df_ma["worker_tag"] == w]
            print(f"\n--- Worker: {w} (総レコード数: {len(sub)}) ---")
            grp = (
                sub.groupby(["core_key", "strategy"])
                .agg(
                    N=("em", "count"),
                    EM=("em", lambda x: x.mean() * 100),
                    F1=("f1", lambda x: x.mean() * 100),
                    Sub=("sub", lambda x: x.mean() * 100),
                    FullGold=("full_gold", lambda x: x.mean() * 100),
                    RetRec=("ret_rec", lambda x: x.mean() * 100),
                    Tasks=("tasks", "mean"),
                    RetCalls=("ret_calls", "mean"),
                    Succ=("task_succ", lambda x: x.mean() * 100),
                    DepF=("task_depfail", lambda x: x.mean() * 100),
                    Abst=("abstain", lambda x: x.mean() * 100),
                    Sec=("sec", "mean"),
                )
                .reset_index()
            )
            grp["core_key"] = pd.Categorical(grp["core_key"], CORE_ORDER, ordered=True)
            grp["strategy"] = pd.Categorical(grp["strategy"], STRATEGIES, ordered=True)
            grp = grp.sort_values(["core_key", "strategy"])
            print(grp.round(2).to_string(index=False))

            grp_out = grp.copy()
            grp_out.insert(0, "worker", w)
            overall_csv_rows.append(grp_out)

            avg = (
                sub.groupby("strategy")
                .agg(
                    N=("em", "count"),
                    EM=("em", lambda x: x.mean() * 100),
                    F1=("f1", lambda x: x.mean() * 100),
                    Sub=("sub", lambda x: x.mean() * 100),
                    FullGold=("full_gold", lambda x: x.mean() * 100),
                    RetRec=("ret_rec", lambda x: x.mean() * 100),
                    Tasks=("tasks", "mean"),
                    RetCalls=("ret_calls", "mean"),
                    Succ=("task_succ", lambda x: x.mean() * 100),
                    DepF=("task_depfail", lambda x: x.mean() * 100),
                    Abst=("abstain", lambda x: x.mean() * 100),
                    Sec=("sec", "mean"),
                )
                .reindex(STRATEGIES)
                .reset_index()
            )
            print(f"\n  [{w} 3モデル合算平均]")
            print(avg.round(2).to_string(index=False))

            avg_out = avg.copy()
            avg_out.insert(0, "core_key", "POOLED_ALL")
            avg_out.insert(0, "worker", w)
            overall_csv_rows.append(avg_out)

        pd.concat(overall_csv_rows, ignore_index=True).round(2).to_csv(
            out_dir / "summary_overall_with_fullgold.csv", index=False
        )

    # ------------------------------------------------------------------
    # [2] Topology x Strategy Cross-tab: FullGold% / Tasks
    # ------------------------------------------------------------------
    topo_detail_rows: List[pd.DataFrame] = []
    topo_pivot_rows: List[Dict[str, Any]] = []
    if not df_ma.empty:
        print_header("[2] トポロジー別 クロス集計（全Gold取得率 FullGold% / 平均タスク数 Tasks）")
        for w in workers_present:
            sub_w = df_ma[df_ma["worker_tag"] == w]
            print(f"\n>>> Worker: {w} <<<")

            scopes = [
                (c, [c], CORE_LABELS[c]) for c in CORE_ORDER if c in sub_w["core_key"].unique()
            ] + [("POOLED_ALL", list(sub_w["core_key"].unique()), "3モデル平均 (Pooled)")]

            for scope_key, core_list, scope_label in scopes:
                sub = sub_w[sub_w["core_key"].isin(core_list)]
                print(f"\n  [{w} | {scope_label}]")
                print(
                    format_crosstab_pair(
                        sub,
                        metric_a="full_gold",
                        metric_b="tasks",
                        scale_a=100.0,
                        scale_b=1.0,
                        fmt_a="{:5.1f}",
                        fmt_b="{:4.2f}",
                        label_a="FullGold%",
                        label_b="Tasks",
                    )
                )

                if scope_key == "POOLED_ALL":
                    print(
                        format_crosstab_pair(
                            sub,
                            metric_a="full_gold",
                            metric_b="ret_calls",
                            scale_a=100.0,
                            scale_b=1.0,
                            fmt_a="{:5.1f}",
                            fmt_b="{:4.2f}",
                            label_a="FullGold%",
                            label_b="RetCalls(実検索回数)",
                        )
                    )
                    print(
                        format_crosstab_pair(
                            sub,
                            metric_a="ret_rec",
                            metric_b="em",
                            scale_a=100.0,
                            scale_b=100.0,
                            fmt_a="{:5.1f}",
                            fmt_b="{:5.1f}",
                            label_a="RetRec%",
                            label_b="EM%",
                        )
                    )

                t_grp = (
                    sub.groupby(["topology", "strategy"])
                    .agg(
                        n=("em", "count"),
                        em=("em", lambda x: x.mean() * 100),
                        f1=("f1", lambda x: x.mean() * 100),
                        sub=("sub", lambda x: x.mean() * 100),
                        full_gold=("full_gold", lambda x: x.mean() * 100),
                        ret_rec=("ret_rec", lambda x: x.mean() * 100),
                        tasks=("tasks", "mean"),
                        ret_calls=("ret_calls", "mean"),
                        task_succ=("task_succ", lambda x: x.mean() * 100),
                        task_depfail=("task_depfail", lambda x: x.mean() * 100),
                        abstain=("abstain", lambda x: x.mean() * 100),
                        sec=("sec", "mean"),
                    )
                    .reset_index()
                )
                t_grp["topology"] = pd.Categorical(t_grp["topology"], TOPOLOGIES, ordered=True)
                t_grp["strategy"] = pd.Categorical(t_grp["strategy"], STRATEGIES, ordered=True)
                t_grp = t_grp.sort_values(["topology", "strategy"])
                t_grp.insert(0, "scope", scope_key)
                t_grp.insert(0, "worker", w)
                topo_detail_rows.append(t_grp)

                piv_fg = sub.pivot_table(index="topology", columns="strategy", values="full_gold", aggfunc="mean") * 100
                piv_tk = sub.pivot_table(index="topology", columns="strategy", values="tasks", aggfunc="mean")
                piv_rc = sub.pivot_table(index="topology", columns="strategy", values="ret_calls", aggfunc="mean")
                piv_em = sub.pivot_table(index="topology", columns="strategy", values="em", aggfunc="mean") * 100
                for topo in [t for t in TOPOLOGIES if t in piv_fg.index]:
                    row_d: Dict[str, Any] = {"worker": w, "scope": scope_key, "topology": topo}
                    for s in STRATEGIES:
                        short = STRAT_SHORT[s]
                        row_d[f"{short}_full_gold"] = round(float(piv_fg.loc[topo, s]), 2) if s in piv_fg.columns else None
                        row_d[f"{short}_tasks"] = round(float(piv_tk.loc[topo, s]), 2) if s in piv_tk.columns else None
                        row_d[f"{short}_ret_calls"] = round(float(piv_rc.loc[topo, s]), 2) if s in piv_rc.columns else None
                        row_d[f"{short}_em"] = round(float(piv_em.loc[topo, s]), 2) if s in piv_em.columns else None
                    topo_pivot_rows.append(row_d)

        if "gemma3_4b" in workers_present and "gemma3_12b" in workers_present:
            p4 = (
                df_ma[df_ma["worker_tag"] == "gemma3_4b"]
                .pivot_table(index="topology", columns="strategy", values="full_gold", aggfunc="mean")
                .reindex(index=TOPOLOGIES, columns=STRATEGIES)
                * 100
            )
            p12 = (
                df_ma[df_ma["worker_tag"] == "gemma3_12b"]
                .pivot_table(index="topology", columns="strategy", values="full_gold", aggfunc="mean")
                .reindex(index=TOPOLOGIES, columns=STRATEGIES)
                * 100
            )
            print("\n  [Delta FullGold% (12B - 4B, 3モデル平均, pt)]")
            print((p12 - p4).round(2).to_string())

        pd.concat(topo_detail_rows, ignore_index=True).round(2).to_csv(
            out_dir / "topology_crosstab_detail.csv", index=False
        )
        pd.DataFrame(topo_pivot_rows).to_csv(
            out_dir / "topology_pivot_fullgold_tasks.csv", index=False
        )

    # ------------------------------------------------------------------
    # [3] All Pairwise McNemar Tests
    # ------------------------------------------------------------------
    pairwise_records: List[Dict[str, Any]] = []
    if not df_ma.empty:
        print_header("[3] 全ペア McNemar 統計的有意差検定（4B & 12B / goal_serial基準 + goal_parallel基準 + 機械分割間）")
        pairs_to_test = [
            ("goal_serial", "mechanical_parallel"),
            ("goal_serial", "mechanical_serial"),
            ("goal_serial", "goal_parallel"),
            ("goal_parallel", "mechanical_parallel"),
            ("goal_parallel", "mechanical_serial"),
            ("goal_parallel", "goal_serial"),
            ("mechanical_serial", "mechanical_parallel"),
        ]

        for w in workers_present:
            sub_w = df_ma[df_ma["worker_tag"] == w]
            print(f"\n>>> Worker: {w} <<<")
            for scope_label, core_list in (
                [(c, [c]) for c in CORE_ORDER if c in sub_w["core_key"].unique()]
                + [("POOLED_ALL", list(sub_w["core_key"].unique()))]
            ):
                sub = sub_w[sub_w["core_key"].isin(core_list)]
                piv = sub.pivot_table(
                    index=["core_key", "question_id"], columns="strategy", values="em", aggfunc="first"
                )
                disp_name = CORE_LABELS.get(scope_label, "3モデル合算 (Pooled)")
                print(f"\n  [{w} | {disp_name}]")
                for s_a, s_b in pairs_to_test:
                    if s_a not in piv.columns or s_b not in piv.columns:
                        continue
                    valid = piv[[s_a, s_b]].dropna()
                    res = mcnemar_exact(valid[s_a].astype(int).tolist(), valid[s_b].astype(int).tolist())
                    print(
                        f"    {s_a:19s} vs {s_b:19s} | N={res['n']:4d} | "
                        f"EM: {res['a_em']:5.2f}% vs {res['b_em']:5.2f}% ({res['diff_pt']:+6.2f}pt) | "
                        f"A_only={res['a_only']:3d}, B_only={res['b_only']:3d} | p={res['p_value']:.4f} {res['sig']}"
                    )
                    pairwise_records.append(
                        {"worker": w, "scope": scope_label, "strategy_a": s_a, "strategy_b": s_b, **res}
                    )

        pd.DataFrame(pairwise_records).to_csv(out_dir / "mcnemar_pairwise_all.csv", index=False)

    # ------------------------------------------------------------------
    # [4] Topology-Stratified McNemar (Pooled across 3 models, 4B & 12B, all 6 pairs)
    # ------------------------------------------------------------------
    topo_mc_records: List[Dict[str, Any]] = []
    if not df_ma.empty:
        print_header("[4] トポロジー別 McNemar 検定（3モデル合算 N=600/トポロジー / 4B & 12B / 全6ペア）")
        topo_pairs = [
            ("goal_serial", "mechanical_parallel"),
            ("goal_serial", "mechanical_serial"),
            ("goal_serial", "goal_parallel"),
            ("goal_parallel", "mechanical_parallel"),
            ("goal_parallel", "mechanical_serial"),
            ("mechanical_serial", "mechanical_parallel"),
        ]
        for w in workers_present:
            sub_w = df_ma[df_ma["worker_tag"] == w]
            print(f"\n>>> Worker: {w} <<<")
            for s_a, s_b in topo_pairs:
                print(f"\n  --- {w}: {s_a} vs {s_b} ---")
                for topo in TOPOLOGIES:
                    sub_t = sub_w[sub_w["topology"] == topo]
                    piv = sub_t.pivot_table(
                        index=["core_key", "question_id"], columns="strategy", values="em", aggfunc="first"
                    )
                    if s_a not in piv.columns or s_b not in piv.columns:
                        continue
                    valid = piv[[s_a, s_b]].dropna()
                    res = mcnemar_exact(valid[s_a].astype(int).tolist(), valid[s_b].astype(int).tolist())
                    print(
                        f"    {topo:12s} | N={res['n']:3d} | "
                        f"{res['a_em']:5.2f}% vs {res['b_em']:5.2f}% ({res['diff_pt']:+6.2f}pt) | "
                        f"A_only={res['a_only']:3d}, B_only={res['b_only']:3d} | p={res['p_value']:.4f} {res['sig']}"
                    )
                    topo_mc_records.append(
                        {"worker": w, "topology": topo, "strategy_a": s_a, "strategy_b": s_b, **res}
                    )

        pd.DataFrame(topo_mc_records).to_csv(out_dir / "mcnemar_by_topology.csv", index=False)

    # ------------------------------------------------------------------
    # [5] Paired 4B vs 12B McNemar Tests
    # ------------------------------------------------------------------
    if "gemma3_4b" in workers_present and "gemma3_12b" in workers_present:
        print_header("[5] Worker スケーリング検定：12B vs 4B（同一モデル・同一方針ペア McNemar）")
        w_records: List[Dict[str, Any]] = []
        piv_w = df_ma.pivot_table(
            index=["core_key", "strategy", "question_id"], columns="worker_tag", values="em", aggfunc="first"
        ).dropna()
        for scope_label, core_list in (
            [(c, [c]) for c in CORE_ORDER if c in df_ma["core_key"].unique()]
            + [("POOLED_ALL", list(df_ma["core_key"].unique()))]
        ):
            disp_name = CORE_LABELS.get(scope_label, "3モデル合算 (Pooled)")
            print(f"\n  [{disp_name}] 12B vs 4B")
            sub = piv_w.loc[piv_w.index.get_level_values("core_key").isin(core_list)]
            for strat in STRATEGIES:
                sub_s = sub.loc[sub.index.get_level_values("strategy") == strat]
                if sub_s.empty:
                    continue
                res = mcnemar_exact(
                    sub_s["gemma3_12b"].astype(int).tolist(), sub_s["gemma3_4b"].astype(int).tolist()
                )
                print(
                    f"    {strat:20s} | N={res['n']:4d} | "
                    f"12B={res['a_em']:5.2f}% vs 4B={res['b_em']:5.2f}% ({res['diff_pt']:+6.2f}pt) | "
                    f"12B_only={res['a_only']:3d}, 4B_only={res['b_only']:3d} | p={res['p_value']:.4f} {res['sig']}"
                )
                w_records.append({"scope": scope_label, "strategy": strat, **res})
        pd.DataFrame(w_records).to_csv(out_dir / "mcnemar_12b_vs_4b.csv", index=False)

    # ------------------------------------------------------------------
    # [6] Single-Agent vs 4B vs 12B Comparison (Per-Model + Pooled + Topology)
    # ------------------------------------------------------------------
    if not df_sa.empty:
        print_header("[6] モデル別・合算 4B vs 12B vs Single-Agent 徹底比較（横並び表 + McNemar検定）")
        sa_comp_records: List[Dict[str, Any]] = []
        sa_topo_mc_records: List[Dict[str, Any]] = []
        sa_topo_rows: List[pd.DataFrame] = []
        model_wide_rows: List[Dict[str, Any]] = []

        for sa_tag in sa_tags:
            sub_sa = df_sa[df_sa["worker_tag"] == sa_tag]
            print(f"\n{'#' * 116}")
            print(f"Single-Agent 条件: {sa_tag} (総レコード数: {len(sub_sa)})")
            print(f"{'#' * 116}")

            sa_sum = (
                sub_sa.groupby("core_key")
                .agg(
                    N=("em", "count"),
                    EM=("em", lambda x: x.mean() * 100),
                    F1=("f1", lambda x: x.mean() * 100),
                    Sub=("sub", lambda x: x.mean() * 100),
                    FullGold=("full_gold", lambda x: x.mean() * 100),
                    RetRec=("ret_rec", lambda x: x.mean() * 100),
                    Tasks=("tasks", "mean"),
                    Abst=("abstain", lambda x: x.mean() * 100),
                    Sec=("sec", "mean"),
                )
                .reindex([c for c in CORE_ORDER if c in sub_sa["core_key"].unique()])
                .reset_index()
            )
            print("\n  [6-A] Single-Agent 単体スコア")
            print(sa_sum.round(2).to_string(index=False))

            if not df_ma.empty:
                print(f"\n  [6-B] モデル別 4B vs 12B vs {sa_tag} 横並び比較（EM% / ΔvsSA / FullGold% / McNemar）")
                scopes = [
                    (c, [c], CORE_LABELS[c]) for c in CORE_ORDER if c in sub_sa["core_key"].unique()
                ] + [("POOLED_ALL", list(sub_sa["core_key"].unique()), "3モデル合算 (Pooled)")]

                for scope_key, core_list, scope_label in scopes:
                    sa_sc = sub_sa[sub_sa["core_key"].isin(core_list)]
                    sa_em = sa_sc["em"].mean() * 100
                    sa_f1 = sa_sc["f1"].mean() * 100
                    sa_fg = sa_sc["full_gold"].mean() * 100
                    sa_rr = sa_sc["ret_rec"].mean() * 100
                    sa_ab = sa_sc["abstain"].mean() * 100
                    sa_sec = sa_sc["sec"].mean()
                    sa_idx = sa_sc.set_index(["core_key", "question_id"])["em"]

                    print(f"\n  === [{scope_label}] vs {sa_tag} ===")
                    print(
                        f"    {'Strategy / Baseline':21s} | {'SA_EM':>6s} | {'4B_EM (ΔSA, p)':^25s} | "
                        f"{'12B_EM (ΔSA, p)':^25s} | {'12B-4B':>7s} | {'FG(SA/4B/12B)':^17s}"
                    )
                    print("    " + "-" * 116)
                    print(
                        f"    {sa_tag:21s} | {sa_em:5.2f}% | {'(baseline)':^25s} | "
                        f"{'(baseline)':^25s} | {'---':>7s} | {f'{sa_fg:4.1f} /  --- /  ---':^17s}"
                    )

                    for strat in STRATEGIES:
                        row_dict: Dict[str, Any] = {
                            "single_agent": sa_tag,
                            "scope": scope_key,
                            "strategy": strat,
                            "sa_em": round(sa_em, 2),
                            "sa_f1": round(sa_f1, 2),
                            "sa_full_gold": round(sa_fg, 2),
                            "sa_ret_rec": round(sa_rr, 2),
                            "sa_abstain": round(sa_ab, 2),
                            "sa_sec": round(sa_sec, 2),
                        }

                        cell_4b = "N/A"
                        cell_12b = "N/A"
                        fg_4b_s = "---"
                        fg_12b_s = "---"
                        em_4b_val = None
                        em_12b_val = None

                        for w in ["gemma3_4b", "gemma3_12b"]:
                            if w not in workers_present:
                                continue
                            ma_sc = df_ma[
                                (df_ma["worker_tag"] == w)
                                & (df_ma["core_key"].isin(core_list))
                                & (df_ma["strategy"] == strat)
                            ]
                            if ma_sc.empty:
                                continue
                            ma_em = ma_sc["em"].mean() * 100
                            ma_f1 = ma_sc["f1"].mean() * 100
                            ma_fg = ma_sc["full_gold"].mean() * 100
                            ma_rr = ma_sc["ret_rec"].mean() * 100
                            ma_ab = ma_sc["abstain"].mean() * 100
                            ma_sec = ma_sc["sec"].mean()

                            ma_idx = ma_sc.set_index(["core_key", "question_id"])["em"]
                            common = ma_idx.index.intersection(sa_idx.index)
                            res = mcnemar_exact(
                                ma_idx.loc[common].astype(int).tolist(),
                                sa_idx.loc[common].astype(int).tolist(),
                            )
                            sa_comp_records.append(
                                {
                                    "scope": scope_key,
                                    "worker": w,
                                    "ma_strategy": strat,
                                    "single_agent": sa_tag,
                                    **res,
                                }
                            )

                            prefix = "w4b" if w == "gemma3_4b" else "w12b"
                            row_dict[f"{prefix}_em"] = round(ma_em, 2)
                            row_dict[f"{prefix}_f1"] = round(ma_f1, 2)
                            row_dict[f"{prefix}_full_gold"] = round(ma_fg, 2)
                            row_dict[f"{prefix}_ret_rec"] = round(ma_rr, 2)
                            row_dict[f"{prefix}_abstain"] = round(ma_ab, 2)
                            row_dict[f"{prefix}_sec"] = round(ma_sec, 2)
                            row_dict[f"{prefix}_diff_vs_sa"] = round(res["diff_pt"], 2)
                            row_dict[f"{prefix}_p_vs_sa"] = round(res["p_value"], 6)
                            row_dict[f"{prefix}_sig_vs_sa"] = res["sig"]

                            fmt_cell = f"{ma_em:5.2f}% ({res['diff_pt']:+5.2f}, {res['sig']:>3s})"
                            if w == "gemma3_4b":
                                cell_4b = fmt_cell
                                fg_4b_s = f"{ma_fg:4.1f}"
                                em_4b_val = ma_em
                            else:
                                cell_12b = fmt_cell
                                fg_12b_s = f"{ma_fg:4.1f}"
                                em_12b_val = ma_em

                        d_12_4 = (
                            f"{em_12b_val - em_4b_val:+6.2f}"
                            if (em_4b_val is not None and em_12b_val is not None)
                            else "  --- "
                        )
                        if em_4b_val is not None and em_12b_val is not None:
                            row_dict["diff_12b_vs_4b"] = round(em_12b_val - em_4b_val, 2)
                        fg_str = f"{sa_fg:4.1f} / {fg_4b_s} / {fg_12b_s}"
                        print(
                            f"    {strat:21s} | {sa_em:5.2f}% | {cell_4b:^25s} | "
                            f"{cell_12b:^25s} | {d_12_4:>7s} | {fg_str:^17s}"
                        )
                        model_wide_rows.append(row_dict)

            print(f"\n  [6-C] {sa_tag} トポロジー別 EM% / FullGold% / RetRec%（モデル別 & 3モデル平均）")
            for scope_key, core_list, scope_label in (
                [(c, [c], CORE_LABELS[c]) for c in CORE_ORDER if c in sub_sa["core_key"].unique()]
                + [("POOLED_ALL", list(sub_sa["core_key"].unique()), "3モデル平均 (Pooled)")]
            ):
                sa_sc = sub_sa[sub_sa["core_key"].isin(core_list)]
                tp_sa = (
                    sa_sc.groupby("topology")
                    .agg(
                        SA_EM=("em", lambda x: x.mean() * 100),
                        SA_FG=("full_gold", lambda x: x.mean() * 100),
                        SA_RetRec=("ret_rec", lambda x: x.mean() * 100),
                    )
                    .reindex(TOPOLOGIES)
                )
                if not df_ma.empty:
                    for w, wshort in [("gemma3_4b", "4B"), ("gemma3_12b", "12B")]:
                        if w not in workers_present:
                            continue
                        for s, sshort in [("goal_serial", "gs"), ("mechanical_serial", "ms"), ("goal_parallel", "gp")]:
                            sub_ms = df_ma[
                                (df_ma["worker_tag"] == w)
                                & (df_ma["core_key"].isin(core_list))
                                & (df_ma["strategy"] == s)
                            ]
                            if not sub_ms.empty:
                                tp_sa[f"{wshort}_{sshort}_EM"] = (
                                    sub_ms.groupby("topology")["em"].mean().reindex(TOPOLOGIES) * 100
                                )
                print(f"\n  --- [{scope_label}] トポロジー別 EM% ({sa_tag} vs 4B / 12B) ---")
                print(tp_sa.round(2).to_string())

                tp_out = tp_sa.reset_index()
                tp_out.insert(0, "scope", scope_key)
                tp_out.insert(0, "single_agent", sa_tag)
                sa_topo_rows.append(tp_out)

            if not df_ma.empty:
                print(f"\n  [6-D] 詳細 McNemar 検定：Multi-Agent (4B / 12B) vs {sa_tag}（モデル別 N=1000 & 合算 N=3000）")
                for scope_key in [c for c in CORE_ORDER if c in sub_sa["core_key"].unique()] + ["POOLED_ALL"]:
                    disp = CORE_LABELS.get(scope_key, "3モデル合算 (Pooled)")
                    print(f"\n    [{disp}]")
                    for w in workers_present:
                        recs = [
                            r
                            for r in sa_comp_records
                            if r["single_agent"] == sa_tag and r["scope"] == scope_key and r["worker"] == w
                        ]
                        for r in recs:
                            print(
                                f"      {w:10s} | {r['ma_strategy']:19s} vs {sa_tag:15s} | N={r['n']:4d} | "
                                f"MA={r['a_em']:5.2f}% vs SA={r['b_em']:5.2f}% ({r['diff_pt']:+6.2f}pt) | "
                                f"MA_only={r['a_only']:3d}, SA_only={r['b_only']:3d} | p={r['p_value']:.4f} {r['sig']}"
                            )

                print(f"\n  [6-E] トポロジー別 McNemar 検定：Multi-Agent (4B / 12B) vs {sa_tag}（3モデル合算 N=600/トポロジー）")
                for w in workers_present:
                    print(f"\n    >>> Worker: {w} vs {sa_tag} <<<")
                    for strat in STRATEGIES:
                        print(f"      --- {strat} vs {sa_tag} ---")
                        for topo in TOPOLOGIES:
                            for scope_key, core_list in (
                                [(c, [c]) for c in CORE_ORDER if c in sub_sa["core_key"].unique()]
                                + [("POOLED_ALL", list(sub_sa["core_key"].unique()))]
                            ):
                                sa_idx = sub_sa[
                                    (sub_sa["topology"] == topo) & (sub_sa["core_key"].isin(core_list))
                                ].set_index(["core_key", "question_id"])["em"]
                                ma_idx = df_ma[
                                    (df_ma["worker_tag"] == w)
                                    & (df_ma["strategy"] == strat)
                                    & (df_ma["topology"] == topo)
                                    & (df_ma["core_key"].isin(core_list))
                                ].set_index(["core_key", "question_id"])["em"]
                                common = ma_idx.index.intersection(sa_idx.index)
                                if len(common) == 0:
                                    continue
                                res = mcnemar_exact(
                                    ma_idx.loc[common].astype(int).tolist(),
                                    sa_idx.loc[common].astype(int).tolist(),
                                )
                                sa_topo_mc_records.append(
                                    {
                                        "scope": scope_key,
                                        "worker": w,
                                        "ma_strategy": strat,
                                        "single_agent": sa_tag,
                                        "topology": topo,
                                        **res,
                                    }
                                )
                                if scope_key == "POOLED_ALL":
                                    print(
                                        f"        {topo:12s} | N={res['n']:3d} | "
                                        f"MA={res['a_em']:5.2f}% vs SA={res['b_em']:5.2f}% ({res['diff_pt']:+6.2f}pt) | "
                                        f"MA_only={res['a_only']:3d}, SA_only={res['b_only']:3d} | p={res['p_value']:.4f} {res['sig']}"
                                    )

        if model_wide_rows:
            pd.DataFrame(model_wide_rows).to_csv(out_dir / "model_comparison_4b_12b_sa.csv", index=False)
        if sa_topo_rows:
            pd.concat(sa_topo_rows, ignore_index=True).round(2).to_csv(
                out_dir / "single_agent_by_topology.csv", index=False
            )
        if sa_comp_records:
            pd.DataFrame(sa_comp_records).to_csv(out_dir / "mcnemar_vs_single_agent_by_model.csv", index=False)
            pd.DataFrame(sa_comp_records).to_csv(out_dir / "mcnemar_vs_single_agent.csv", index=False)
        if sa_topo_mc_records:
            pd.DataFrame(sa_topo_mc_records).to_csv(out_dir / "mcnemar_vs_single_agent_by_topology.csv", index=False)

    # ------------------------------------------------------------------
    # [7] NEW: Unified Topology x (Single(k=3) / Single(k=6) / 4B / 12B) Tables per Core Model (3 Models + Pooled)
    # ------------------------------------------------------------------
    present_cores = [
        c
        for c in CORE_ORDER
        if (not df_ma.empty and c in df_ma["core_key"].unique())
        or (not df_sa.empty and c in df_sa["core_key"].unique())
    ]
    if present_cores:
        sa_label_list = "/".join(sa_short_label(t) for t in sa_tags) if sa_tags else "Single-Agentなし"
        print_header(
            f"[7] モデル別 トポロジー × ({sa_label_list} / 4B / 12B) 統合集計表（3モデル別 + 合算平均）"
        )
        print("  ※列の略称: mp=mechanical_parallel, ms=mechanical_serial, gp=goal_parallel, gs=goal_serial")

        unified_scopes = [(c, [c], CORE_LABELS[c]) for c in present_cores] + [
            ("POOLED_ALL", present_cores, "3モデル平均 (Pooled)")
        ]

        em_csv_frames: List[pd.DataFrame] = []
        fg_csv_frames: List[pd.DataFrame] = []
        f1_csv_frames: List[pd.DataFrame] = []
        ret_csv_frames: List[pd.DataFrame] = []
        long_rows: List[Dict[str, Any]] = []

        for scope_key, core_list, scope_label in unified_scopes:
            tab_em = build_unified_topology_table(
                df_ma, df_sa, core_list, workers_present, sa_tags, metric="em", scale=100.0
            )
            tab_fg = build_unified_topology_table(
                df_ma, df_sa, core_list, workers_present, sa_tags, metric="full_gold", scale=100.0
            )
            tab_f1 = build_unified_topology_table(
                df_ma, df_sa, core_list, workers_present, sa_tags, metric="f1", scale=100.0
            )
            tab_rr = build_unified_topology_table(
                df_ma, df_sa, core_list, workers_present, sa_tags, metric="ret_rec", scale=100.0
            )

            print(f"\n{'-' * 116}")
            print(f"  モデル: {scope_label}")
            print(f"{'-' * 116}")
            print("  (a) EM%（完全一致率）")
            print(format_unified_table_str(tab_em, fmt="{:6.1f}"))
            print("\n  (b) FullGold%（全Gold文書取得率）")
            print(format_unified_table_str(tab_fg, fmt="{:6.1f}"))
            print("\n  (c) F1%")
            print(format_unified_table_str(tab_f1, fmt="{:6.1f}"))

            for frame_list, tab in [
                (em_csv_frames, tab_em),
                (fg_csv_frames, tab_fg),
                (f1_csv_frames, tab_f1),
                (ret_csv_frames, tab_rr),
            ]:
                out_df = tab.reset_index().rename(columns={"index": "topology"})
                out_df.insert(0, "model", scope_label)
                out_df.insert(0, "scope", scope_key)
                frame_list.append(out_df)

            # Long format with all metrics for plotting / pivot tables
            for col_name in tab_em.columns:
                for topo in tab_em.index:
                    long_rows.append(
                        {
                            "scope": scope_key,
                            "model": scope_label,
                            "topology": topo,
                            "condition": col_name,
                            "em": round(float(tab_em.loc[topo, col_name]), 2),
                            "full_gold": round(float(tab_fg.loc[topo, col_name]), 2),
                            "f1": round(float(tab_f1.loc[topo, col_name]), 2),
                            "ret_rec": round(float(tab_rr.loc[topo, col_name]), 2),
                        }
                    )

        pd.concat(em_csv_frames, ignore_index=True).round(2).to_csv(
            out_dir / "topology_by_model_4b_12b_sa_em.csv", index=False
        )
        pd.concat(fg_csv_frames, ignore_index=True).round(2).to_csv(
            out_dir / "topology_by_model_4b_12b_sa_fullgold.csv", index=False
        )
        pd.concat(f1_csv_frames, ignore_index=True).round(2).to_csv(
            out_dir / "topology_by_model_4b_12b_sa_f1.csv", index=False
        )
        pd.concat(ret_csv_frames, ignore_index=True).round(2).to_csv(
            out_dir / "topology_by_model_4b_12b_sa_retrec.csv", index=False
        )
        pd.DataFrame(long_rows).to_csv(
            out_dir / "topology_by_model_4b_12b_sa_long.csv", index=False
        )

    print(f"\nCSV出力完了: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="4B・12B・Single-Agent(k=3, k=6等) の一括集計（モデル別トポロジー統合表 + 全ペア McNemar 検定）"
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="JSONL 格納ディレクトリ")
    parser.add_argument("--benchmark-prefix", type=str, default="en_benchmark_1000", help="対象ベンチマーク名")
    parser.add_argument("--out-dir", type=Path, default=Path("results/analysis"), help="CSV 出力先ディレクトリ")
    args = parser.parse_args()
    run_analysis(args.results_dir, args.benchmark_prefix, args.out_dir)


if __name__ == "__main__":
    main()
