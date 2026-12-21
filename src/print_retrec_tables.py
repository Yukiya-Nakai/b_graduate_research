import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

STRATEGIES = [
    "mechanical_parallel",
    "mechanical_serial",
    "goal_parallel",
    "goal_serial",
]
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


def load_retrec_records(path: Path, core_key: str, worker_tag: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            gold_titles = list(
                {t.lower().strip() for t in (r.get("gold_doc_titles") or []) if str(t).strip()}
            )
            ret_titles = set()
            for tr in (r.get("task_results") or {}).values():
                for did in (tr.get("retrieved_doc_ids") or []):
                    ret_titles.add(extract_doc_title(did))

            ret_rec = (
                sum(1 for g in gold_titles if g in ret_titles) / len(gold_titles)
                if gold_titles
                else float("nan")
            )
            rows.append(
                {
                    "worker_tag": worker_tag,
                    "core_key": core_key,
                    "topology": r.get("topology_type", ""),
                    "strategy": r["strategy_name"],
                    "ret_rec": ret_rec,
                }
            )
    return rows


def build_retrec_table(
    df_ma: pd.DataFrame,
    df_sa: pd.DataFrame,
    core_list: List[str],
    workers_present: List[str],
    sa_tags: List[str],
) -> pd.DataFrame:
    cols_data: Dict[str, List[float]] = {}
    row_labels = TOPOLOGIES + ["OVERALL"]

    def _extract_col(sub: pd.DataFrame) -> List[float]:
        vals: List[float] = []
        for topo in TOPOLOGIES:
            st = sub[sub["topology"] == topo]["ret_rec"]
            vals.append(float(st.mean() * 100.0) if len(st) > 0 else float("nan"))
        vals.append(float(sub["ret_rec"].mean() * 100.0) if len(sub) > 0 else float("nan"))
        return vals

    for sa_tag in sa_tags:
        sub_sa = df_sa[(df_sa["worker_tag"] == sa_tag) & (df_sa["core_key"].isin(core_list))]
        if not sub_sa.empty:
            cols_data[sa_short_label(sa_tag)] = _extract_col(sub_sa)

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


def format_table(df_tab: pd.DataFrame, fmt: str = "{:6.1f}") -> str:
    cols = list(df_tab.columns)
    col_w = max(8, max((len(c) for c in cols), default=8))
    header = f"  {'Topology':12s} | " + " | ".join(f"{c:^{col_w}s}" for c in cols)
    sep = "  " + "-" * (len(header) - 2)
    lines = [header, sep]
    for idx in df_tab.index:
        if idx == "OVERALL":
            lines.append(sep)
        cells = [
            f"{fmt.format(df_tab.loc[idx, c]):^{col_w}s}"
            if pd.notna(df_tab.loc[idx, c])
            else f"{'---':^{col_w}s}"
            for c in cols
        ]
        lines.append(f"  {str(idx):12s} | " + " | ".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3モデル別（+合算平均）トポロジー × SA / 4B / 12B の RetRec% 集計表を出力"
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="JSONL格納ディレクトリ")
    parser.add_argument("--benchmark-prefix", type=str, default="en_benchmark_1000", help="ベンチマーク名")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/analysis/topology_by_model_4b_12b_sa_retrec.csv"),
        help="CSV保存先（--no-csvで保存スキップ）",
    )
    parser.add_argument("--no-csv", action="store_true", help="CSVを保存せず標準出力のみ表示")
    args = parser.parse_args()

    ma_rows: List[Dict[str, Any]] = []
    sa_rows: List[Dict[str, Any]] = []

    for path in sorted(args.results_dir.glob(f"{args.benchmark_prefix}__*.jsonl")):
        if "_errors" in path.name or "_1st" in path.name:
            continue
        parts = path.stem.split("__")
        if len(parts) < 3:
            continue
        core_key = parts[1]
        worker_tag = "__".join(parts[2:])
        if core_key not in CORE_LABELS:
            continue
        if worker_tag.startswith("single_agent"):
            sa_rows.extend(load_retrec_records(path, core_key, worker_tag))
        elif worker_tag in ("gemma3_4b", "gemma3_12b"):
            ma_rows.extend(load_retrec_records(path, core_key, worker_tag))

    df_ma = pd.DataFrame(ma_rows)
    df_sa = pd.DataFrame(sa_rows)
    if df_ma.empty and df_sa.empty:
        print(f"[Error] 対象ファイルが見つかりません: {args.results_dir}/{args.benchmark_prefix}__*.jsonl")
        return

    workers_present = [
        w for w in ["gemma3_4b", "gemma3_12b"] if not df_ma.empty and w in df_ma["worker_tag"].unique()
    ]
    sa_tags = sorted(df_sa["worker_tag"].unique(), key=sa_sort_key) if not df_sa.empty else []
    present_cores = [
        c
        for c in CORE_ORDER
        if (not df_ma.empty and c in df_ma["core_key"].unique())
        or (not df_sa.empty and c in df_sa["core_key"].unique())
    ]

    scopes = [(c, [c], CORE_LABELS[c]) for c in present_cores] + [
        ("POOLED_ALL", present_cores, "3モデル平均 (Pooled)")
    ]

    csv_frames: List[pd.DataFrame] = []
    for scope_key, core_list, scope_label in scopes:
        tab_rr = build_retrec_table(df_ma, df_sa, core_list, workers_present, sa_tags)
        print("\n" + "-" * 116)
        print(f"  モデル: {scope_label}")
        print("-" * 116)
        print("  (d) RetRec%（検索再現率）")
        print(format_table(tab_rr, fmt="{:6.1f}"))

        out_df = tab_rr.reset_index().rename(columns={"index": "topology"})
        out_df.insert(0, "model", scope_label)
        out_df.insert(0, "scope", scope_key)
        csv_frames.append(out_df)

    if not args.no_csv and csv_frames:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(csv_frames, ignore_index=True).round(2).to_csv(args.out_csv, index=False)
        print(f"\nCSV出力完了: {args.out_csv}")


if __name__ == "__main__":
    main()
