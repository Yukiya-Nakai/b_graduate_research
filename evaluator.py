import csv
import json
import math
import re
import string
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

RESULTS_DIR = Path("results")
STRATEGIES_ORDER = [
    "mechanical_parallel",
    "mechanical_serial",
    "goal_parallel",
    "goal_serial",
]
TOPOLOGIES_ORDER = [
    "single_hop",
    "parallel",
    "serial",
    "hybrid_dag",
    "frames_hard",
]


# ==========================================
# 1. SQuAD / HotpotQA / MuSiQue 準拠のテキスト正規化 & EM / F1 / Substring
# ==========================================
def normalize_answer(text: str) -> str:
    """小文字化・句読点除去・英語冠詞(a/an/the)除去・空白正規化を行う標準処理"""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def exact_match_score(pred: str, golds: List[str]) -> float:
    norm_pred = normalize_answer(pred)
    if not norm_pred or norm_pred == "insufficientinfo":
        return 0.0
    return 1.0 if any(norm_pred == normalize_answer(g) for g in golds if g) else 0.0


def substring_match_score(pred: str, golds: List[str]) -> float:
    """短答に軽微な単位や補足が残った場合の補助指標（正規化正解が予測に含まれるか）"""
    norm_pred = normalize_answer(pred)
    if not norm_pred or norm_pred == "insufficientinfo":
        return 0.0
    for g in golds:
        norm_g = normalize_answer(g)
        if norm_g and (norm_g in norm_pred):
            return 1.0
    return 0.0


def token_f1_score(pred: str, golds: List[str]) -> float:
    norm_pred = normalize_answer(pred)
    if not norm_pred or norm_pred == "insufficientinfo":
        return 0.0
    pred_tokens = norm_pred.split()
    if not pred_tokens:
        return 0.0

    best_f1 = 0.0
    for g in golds:
        gold_tokens = normalize_answer(g).split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


# ==========================================
# 2. Retrieval Recall（根拠記事タイトルの回収率）とDAG統計
# ==========================================
def extract_title_from_doc_id(doc_id: str) -> str:
    """'prefix::Title::chunk_0' または '2wiki::Title' からタイトル部を抽出"""
    parts = doc_id.split("::")
    return parts[1].strip().lower() if len(parts) >= 2 else doc_id.strip().lower()


def compute_retrieval_recall(gold_titles: List[str], task_results: Dict[str, Any]) -> float:
    if not gold_titles:
        return 0.0
    retrieved_titles = set()
    for res in task_results.values():
        for doc_id in res.get("retrieved_doc_ids", []):
            retrieved_titles.add(extract_title_from_doc_id(doc_id))
    gold_norm = {t.strip().lower() for t in gold_titles if t}
    if not gold_norm:
        return 0.0
    hits = len(gold_norm & retrieved_titles)
    return hits / len(gold_norm)


def mcnemar_test(em_map_a: Dict[str, float], em_map_b: Dict[str, float]) -> Tuple[int, int, int, float]:
    """
    共通質問集合における方針A vs 方針BのMcNemar検定（連続性補正付きカイ二乗近似）。
    返り値: (共通問数N, Aのみ正解数b, Bのみ正解数c, 両側p値)
    """
    common_qids = set(em_map_a.keys()) & set(em_map_b.keys())
    b = 0  # A正解・B不正解
    c = 0  # A不正解・B正解
    for qid in common_qids:
        a_ok = em_map_a[qid] >= 0.5
        b_ok = em_map_b[qid] >= 0.5
        if a_ok and not b_ok:
            b += 1
        elif (not a_ok) and b_ok:
            c += 1
    if b + c == 0:
        return len(common_qids), b, c, 1.0
    # 連続性補正付きMcNemar統計量 (df=1 のカイ二乗分布 -> erfc で厳密p値算出)
    chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / (b + c)
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return len(common_qids), b, c, p_value


# ==========================================
# 3. JSONLログの集計とレポート出力
# ==========================================
def evaluate_jsonl(jsonl_path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return [], []

    run_name = jsonl_path.stem
    print(f"\n{'=' * 96}")
    print(f"評価対象ファイル: {jsonl_path.name}（読み込みレコード数: {len(records)}）")
    print(f"{'=' * 96}")

    # strategy -> metrics list / (strategy, topology) -> metrics list
    by_strategy: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    by_strat_topo: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    em_by_strategy: Dict[str, Dict[str, float]] = defaultdict(dict)

    for rec in records:
        strat = rec["strategy_name"]
        topo = rec.get("topology_type", "unknown")
        qid = rec.get("question_id", "")
        pred = rec.get("final_output", {}).get("final_answer", "")
        golds = rec.get("gold_answer_aliases") or [rec.get("gold_answer", "")]
        task_results = rec.get("task_results", {})

        n_tasks = max(1, len(task_results))
        n_succ = sum(1 for r in task_results.values() if r.get("status") == "SUCCESS")
        n_insuff = sum(1 for r in task_results.values() if r.get("status") == "INSUFFICIENT_INFO")
        n_depfail = sum(1 for r in task_results.values() if r.get("status") == "DEPENDENCY_FAILED")

        em = exact_match_score(pred, golds)
        f1 = token_f1_score(pred, golds)
        sub = substring_match_score(pred, golds)
        rec_recall = compute_retrieval_recall(rec.get("gold_doc_titles", []), task_results)
        is_suff = 1.0 if rec.get("final_output", {}).get("is_sufficient", False) else 0.0

        m = {
            "em": em,
            "f1": f1,
            "sub": sub,
            "ret_recall": rec_recall,
            "is_suff": is_suff,
            "n_tasks": float(len(task_results)),
            "succ_rate": n_succ / n_tasks,
            "insuff_rate": n_insuff / n_tasks,
            "depfail_rate": n_depfail / n_tasks,
            "time_sec": float(rec.get("total_time_sec", 0.0)),
        }
        by_strategy[strat].append(m)
        by_strat_topo[(strat, topo)].append(m)
        em_by_strategy[strat][qid] = em

    def avg(items: List[Dict[str, float]], key: str) -> float:
        return sum(x[key] for x in items) / len(items) if items else 0.0

    # --- A. 全体集計テーブル ---
    overall_rows: List[Dict[str, Any]] = []
    print("\n[1] 分割方針別 総合結果")
    header = (
        f"{'Strategy':<21} | {'N':>4} | {'EM%':>6} | {'F1%':>6} | {'Sub%':>6} | "
        f"{'RetRec%':>7} | {'Tasks':>5} | {'Succ%':>6} | {'DepF%':>6} | {'Sec':>5}"
    )
    print(header)
    print("-" * len(header))
    for strat in STRATEGIES_ORDER:
        items = by_strategy.get(strat, [])
        if not items:
            continue
        row = {
            "run": run_name,
            "strategy": strat,
            "n": len(items),
            "em": round(avg(items, "em") * 100, 2),
            "f1": round(avg(items, "f1") * 100, 2),
            "sub": round(avg(items, "sub") * 100, 2),
            "ret_recall": round(avg(items, "ret_recall") * 100, 2),
            "avg_tasks": round(avg(items, "n_tasks"), 2),
            "task_succ": round(avg(items, "succ_rate") * 100, 2),
            "task_insuff": round(avg(items, "insuff_rate") * 100, 2),
            "task_depfail": round(avg(items, "depfail_rate") * 100, 2),
            "avg_sec": round(avg(items, "time_sec"), 2),
        }
        overall_rows.append(row)
        print(
            f"{strat:<21} | {row['n']:>4} | {row['em']:>6.2f} | {row['f1']:>6.2f} | {row['sub']:>6.2f} | "
            f"{row['ret_recall']:>7.2f} | {row['avg_tasks']:>5.2f} | {row['task_succ']:>6.2f} | "
            f"{row['task_depfail']:>6.2f} | {row['avg_sec']:>5.2f}"
        )

    # --- B. 5トポロジー別クロス集計（EM / F1） ---
    topo_rows: List[Dict[str, Any]] = []
    print("\n[2] トポロジー別 クロス集計（EM% / F1%）")
    t_header = f"{'Topology':<13} | " + " | ".join(f"{s[:13]:^15}" for s in STRATEGIES_ORDER)
    print(t_header)
    print("-" * len(t_header))
    for topo in TOPOLOGIES_ORDER:
        cells = []
        for strat in STRATEGIES_ORDER:
            items = by_strat_topo.get((strat, topo), [])
            em_v = round(avg(items, "em") * 100, 1)
            f1_v = round(avg(items, "f1") * 100, 1)
            cells.append(f"{em_v:>5.1f} / {f1_v:>5.1f}  ")
            if items:
                topo_rows.append(
                    {
                        "run": run_name,
                        "topology": topo,
                        "strategy": strat,
                        "n": len(items),
                        "em": round(avg(items, "em") * 100, 2),
                        "f1": round(avg(items, "f1") * 100, 2),
                        "sub": round(avg(items, "sub") * 100, 2),
                        "ret_recall": round(avg(items, "ret_recall") * 100, 2),
                        "avg_tasks": round(avg(items, "n_tasks"), 2),
                    }
                )
        print(f"{topo:<13} | " + " | ".join(cells))

    # --- C. McNemar検定（goal_serial vs 他3方針、EMベース） ---
    if "goal_serial" in em_by_strategy:
        print("\n[3] McNemar 統計的有意差検定（基準: goal_serial vs 他方針 / EMベース）")
        for other in STRATEGIES_ORDER:
            if other == "goal_serial" or other not in em_by_strategy:
                continue
            n_common, b, c, p_val = mcnemar_test(em_by_strategy["goal_serial"], em_by_strategy[other])
            sig = "*** (p<0.001)" if p_val < 0.001 else "** (p<0.01)" if p_val < 0.01 else "* (p<0.05)" if p_val < 0.05 else "n.s."
            print(
                f"  goal_serial vs {other:<20} | N={n_common:>4} | "
                f"goal_serialのみ正解={b:>3}, {other}のみ正解={c:>3} | p={p_val:.4f} {sig}"
            )

    return overall_rows, topo_rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    jsonl_files = sorted(
        p for p in RESULTS_DIR.glob("*.jsonl") if not p.name.endswith("_errors.jsonl")
    )
    if not jsonl_files:
        print(f"{RESULTS_DIR} 内に評価対象の .jsonl ファイルが見つかりません。")
        return

    all_overall: List[Dict[str, Any]] = []
    all_topo: List[Dict[str, Any]] = []

    for jp in jsonl_files:
        o_rows, t_rows = evaluate_jsonl(jp)
        all_overall.extend(o_rows)
        all_topo.extend(t_rows)

    write_csv(RESULTS_DIR / "summary_overall.csv", all_overall)
    write_csv(RESULTS_DIR / "summary_by_topology.csv", all_topo)
    print(f"\nCSV集計ファイルを出力しました: {RESULTS_DIR / 'summary_overall.csv'}, {RESULTS_DIR / 'summary_by_topology.csv'}")


if __name__ == "__main__":
    main()
