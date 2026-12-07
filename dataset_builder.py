import ast
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import requests
from datasets import load_dataset

DATA_DIR = Path("data")
WIKI_CACHE_PATH = DATA_DIR / "wiki_cache.json"
RANDOM_SEED = 42

# Wikimedia APIポリシー準拠のため、自身のGitHubリポジトリURLまたはメールアドレスへ書き換えてください
WIKI_HEADERS = {
    "User-Agent": "MultiAgentRAGResearchBot/1.0 (https://github.com/your-id/your-repo; your-email@example.com) python-requests"
}


class PersistentWikiFetcher:
    """レート制限（0.55秒間隔・Retry-After自動待機）とディスクキャッシュを備えたWikipedia取得クラス"""

    def __init__(
        self,
        cache_path: Path = WIKI_CACHE_PATH,
        save_every: int = 20,
        min_interval: float = 0.55,
        max_retries: int = 5,
    ):
        self.cache_path = cache_path
        self.save_every = save_every
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._dirty_count = 0
        self._last_req_time = 0.0
        self.session = requests.Session()
        self.session.headers.update(WIKI_HEADERS)

        if cache_path.exists():
            self.cache: Dict[str, Optional[str]] = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            self.cache = {}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        self._dirty_count = 0

    def _wait_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_req_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def fetch(self, title: str, lang: str = "en") -> Optional[str]:
        key = f"{lang}::{title}"
        if key in self.cache:
            return self.cache[key]

        endpoint = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
        }

        result: Optional[str] = None
        for attempt in range(self.max_retries):
            self._wait_rate_limit()
            self._last_req_time = time.monotonic()
            try:
                resp = self.session.get(endpoint, params=params, timeout=20)

                if resp.status_code in (429, 503):
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait_sec = float(retry_after) + 1.0
                    else:
                        wait_sec = 5.0 * (2 ** attempt)
                    print(
                        f"  [RateLimit {resp.status_code}] {wait_sec:.1f}秒待機して再試行 "
                        f"({attempt + 1}/{self.max_retries}): {key}"
                    )
                    self.save()
                    time.sleep(wait_sec)
                    continue

                resp.raise_for_status()
                pages = resp.json().get("query", {}).get("pages", {})
                for page_id, page_data in pages.items():
                    if page_id != "-1":
                        result = page_data.get("extract")
                        break

                self.cache[key] = result
                self._dirty_count += 1
                if self._dirty_count >= self.save_every:
                    self.save()
                return result

            except Exception as e:
                wait_sec = 3.0 * (2 ** attempt)
                print(f"  [Warn] Wikipedia取得失敗 ({key}) [{attempt + 1}/{self.max_retries}]: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(wait_sec)

        return None


def chunk_text(
    text: str,
    doc_prefix: str,
    title: str,
    lang: str = "en",
    max_units: int = 350,
    overlap: int = 50,
) -> List[Dict[str, str]]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: List[Dict[str, str]] = []
    if lang == "en":
        words = cleaned.split(" ")
        step = max(1, max_units - overlap)
        for idx, start in enumerate(range(0, len(words), step)):
            piece = " ".join(words[start : start + max_units])
            chunks.append(
                {
                    "doc_id": f"{doc_prefix}::{title}::chunk_{idx}",
                    "content": f"[Title: {title}]\n{piece}",
                }
            )
            if start + max_units >= len(words):
                break
    else:
        ja_max, ja_overlap = 500, 100
        step = max(1, ja_max - ja_overlap)
        for idx, start in enumerate(range(0, len(cleaned), step)):
            piece = cleaned[start : start + ja_max]
            chunks.append(
                {
                    "doc_id": f"{doc_prefix}::{title}::chunk_{idx}",
                    "content": f"[タイトル: {title}]\n{piece}",
                }
            )
            if start + ja_max >= len(cleaned):
                break
    return chunks


def extract_title_from_wiki_url(url: str) -> Optional[str]:
    parsed = urlparse(url)
    if "/wiki/" not in parsed.path:
        return None
    return unquote(parsed.path.split("/wiki/", 1)[1]).replace("_", " ")


def parse_possible_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        val_s = val.strip()
        if not val_s:
            return []
        for parser in (ast.literal_eval, json.loads):
            try:
                parsed = parser(val_s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except Exception:
                pass
        return [val_s]
    return []


def sample_balanced_by_prefix(
    rows: List[Dict[str, Any]],
    prefixes: Tuple[str, ...],
    target_n: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    指定プレフィックス群（例: 2hop__, 3hop1__, 4hop1__）からラウンドロビンで均等抽出する。
    母数が少ないサブタイプが尽きた場合は、残りのサブタイプから自動補填して target_n 件を確実に揃える。
    先頭数件を切り出す smoke セットにも全サブタイプが偏りなく混ざる利点がある。
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {p: [] for p in prefixes}
    for row in rows:
        rid = str(row.get("id", ""))
        for p in prefixes:
            if rid.startswith(p):
                buckets[p].append(row)
                break

    for p in prefixes:
        rng.shuffle(buckets[p])

    selected: List[Dict[str, Any]] = []
    cursors: Dict[str, int] = {p: 0 for p in prefixes}
    while len(selected) < target_n:
        progressed = False
        for p in prefixes:
            if len(selected) >= target_n:
                break
            idx = cursors[p]
            if idx < len(buckets[p]):
                selected.append(buckets[p][idx])
                cursors[p] += 1
                progressed = True
        if not progressed:
            break
    return selected


def build_english_benchmark(
    n_test_per_category: int = 200,
    n_smoke_per_category: int = 5,
    extra_distractor_docs: int = 500,
) -> None:
    """
    案B構成の英語ベンチマーク（Test: 200×5=1,000問, Smoke: 5×5=25問）と凍結コーパスを構築する。
      - single_hop  : PopQA
      - parallel    : 2WikiMultiHopQA (comparison)
      - serial      : MuSiQue (2hop / 3hop1 / 4hop1 均等層化)
      - hybrid_dag  : MuSiQue (3hop2 / 4hop2 / 4hop3 均等層化)
      - frames_hard : FRAMES
    """
    rng = random.Random(RANDOM_SEED)
    fetcher = PersistentWikiFetcher()
    total_per_cat = n_test_per_category + n_smoke_per_category

    test_questions: List[Dict[str, Any]] = []
    smoke_questions: List[Dict[str, Any]] = []
    corpus_map: Dict[str, Dict[str, str]] = {}

    def add_doc(doc_id: str, content: str) -> None:
        if doc_id not in corpus_map and content.strip():
            corpus_map[doc_id] = {"doc_id": doc_id, "content": content}

    def split_and_store(cat_items: List[Dict[str, Any]]) -> None:
        smoke_questions.extend(cat_items[:n_smoke_per_category])
        test_questions.extend(cat_items[n_smoke_per_category:total_per_cat])

    # --------------------------------------------------
    # 1. 2WikiMultiHopQA: 純並列 (comparison) 専用
    # --------------------------------------------------
    print(f"[1/5] 2WikiMultiHopQA (comparison) から {total_per_cat} 問を抽出中...")
    ds_2wiki = load_dataset("framolfese/2WikiMultihopQA", split="validation")
    comp_rows = [r for r in ds_2wiki if r.get("type") == "comparison"]
    sampled_comp = rng.sample(comp_rows, min(total_per_cat, len(comp_rows)))

    parallel_items: List[Dict[str, Any]] = []
    for row in sampled_comp:
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            add_doc(f"2wiki::{title}", f"[Title: {title}]\n{' '.join(sents)}")
        ans = str(row["answer"])
        parallel_items.append(
            {
                "question_id": f"2wiki_parallel_{row['id']}",
                "source": "2WikiMultiHopQA",
                "topology_type": "parallel",
                "sub_topology": "comparison",
                "lang": "en",
                "question": row["question"],
                "gold_answer": ans,
                "gold_answer_aliases": [ans],
                "gold_doc_titles": list(set(row["supporting_facts"]["title"])),
                "gold_decomposition": row.get("evidences", []),
            }
        )
    split_and_store(parallel_items)

    # --------------------------------------------------
    # 2. MuSiQue: 純直列 (2hop/3hop1/4hop1) & 分岐合流型DAG (3hop2/4hop2/4hop3)
    # --------------------------------------------------
    print(f"[2/5] MuSiQue から serial / hybrid_dag 各 {total_per_cat} 問を均等層化抽出中...")
    ds_musique = load_dataset("bdsaglam/musique", split="validation")
    answerable_musique = [r for r in ds_musique if r.get("answerable", True)]

    serial_rows = sample_balanced_by_prefix(
        answerable_musique, ("2hop__", "3hop1__", "4hop1__"), total_per_cat, rng
    )
    hybrid_rows = sample_balanced_by_prefix(
        answerable_musique, ("3hop2__", "4hop2__", "4hop3__"), total_per_cat, rng
    )

    for topo_label, sampled_rows in [("serial", serial_rows), ("hybrid_dag", hybrid_rows)]:
        items: List[Dict[str, Any]] = []
        for row in sampled_rows:
            gold_titles: List[str] = []
            for para in row.get("paragraphs", []):
                title = para["title"]
                add_doc(
                    f"musique::{title}::{para['idx']}",
                    f"[Title: {title}]\n{para['paragraph_text']}",
                )
                if para.get("is_supporting"):
                    gold_titles.append(title)
            ans = str(row["answer"])
            aliases = list(dict.fromkeys([ans] + [str(a) for a in row.get("answer_aliases", [])]))
            sub_topo = str(row["id"]).split("__", 1)[0]
            items.append(
                {
                    "question_id": f"musique_{topo_label}_{row['id']}",
                    "source": "MuSiQue",
                    "topology_type": topo_label,
                    "sub_topology": sub_topo,
                    "lang": "en",
                    "question": row["question"],
                    "gold_answer": ans,
                    "gold_answer_aliases": aliases,
                    "gold_doc_titles": list(set(gold_titles)),
                    "gold_decomposition": row.get("question_decomposition", []),
                }
            )
        split_and_store(items)

    # --------------------------------------------------
    # 3. 追加ディストラクタ文書の投入
    # --------------------------------------------------
    print(f"[3/5] 追加ディストラクタ文書（最大 {extra_distractor_docs} 件）を投入中...")
    added_noise = 0
    for row in rng.sample(list(ds_2wiki), min(400, len(ds_2wiki))):
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            doc_id = f"2wiki::{title}"
            if doc_id not in corpus_map:
                add_doc(doc_id, f"[Title: {title}]\n{' '.join(sents)}")
                added_noise += 1
                if added_noise >= extra_distractor_docs:
                    break
        if added_noise >= extra_distractor_docs:
            break

    # --------------------------------------------------
    # 4. PopQA: 単一ホップ
    # --------------------------------------------------
    print(f"[4/5] PopQA から {total_per_cat} 問を抽出＆Wikipedia凍結中...")
    ds_popqa = load_dataset("akariasai/PopQA", split="test")
    popqa_candidates = [r for r in ds_popqa if r.get("s_wiki_title")]
    rng.shuffle(popqa_candidates)

    popqa_items: List[Dict[str, Any]] = []
    for row in popqa_candidates:
        if len(popqa_items) >= total_per_cat:
            break
        title = str(row["s_wiki_title"]).strip()
        extract = fetcher.fetch(title, lang="en")
        if not extract:
            continue
        for ch in chunk_text(extract, doc_prefix="popqa", title=title, lang="en")[:3]:
            add_doc(ch["doc_id"], ch["content"])
        possible_answers = parse_possible_list(row.get("possible_answers", []))
        primary_ans = possible_answers[0] if possible_answers else str(row.get("obj", ""))
        aliases = list(dict.fromkeys([primary_ans] + possible_answers))
        popqa_items.append(
            {
                "question_id": f"popqa_{row['id']}",
                "source": "PopQA",
                "topology_type": "single_hop",
                "sub_topology": "1hop",
                "lang": "en",
                "question": row["question"],
                "gold_answer": primary_ans,
                "gold_answer_aliases": aliases,
                "gold_doc_titles": [title],
                "gold_decomposition": [],
            }
        )
        if len(popqa_items) % 50 == 0:
            print(f"    PopQA 進捗: {len(popqa_items)}/{total_per_cat}")
    split_and_store(popqa_items)

    # --------------------------------------------------
    # 5. FRAMES: 高難度マルチホップ
    # --------------------------------------------------
    print(f"[5/5] FRAMES から {total_per_cat} 問を抽出＆参照Wikipedia凍結中...")
    ds_frames = load_dataset("google/frames-benchmark", split="test")
    frames_list = list(ds_frames)
    rng.shuffle(frames_list)

    frames_items: List[Dict[str, Any]] = []
    for idx, row in enumerate(frames_list):
        if len(frames_items) >= total_per_cat:
            break
        wiki_urls = parse_possible_list(row.get("wiki_links", []))
        titles = list(dict.fromkeys([t for u in wiki_urls if (t := extract_title_from_wiki_url(u))]))
        if not titles:
            continue

        article_texts: List[Tuple[str, str]] = []
        all_ok = True
        for title in titles:
            text = fetcher.fetch(title, lang="en")
            if not text:
                all_ok = False
                break
            article_texts.append((title, text))
        if not all_ok:
            continue

        for title, text in article_texts:
            for ch in chunk_text(text, doc_prefix="frames", title=title, lang="en"):
                add_doc(ch["doc_id"], ch["content"])

        ans = str(row["Answer"])
        frames_items.append(
            {
                "question_id": f"frames_{row.get('Unnamed: 0', idx)}",
                "source": "FRAMES",
                "topology_type": "frames_hard",
                "sub_topology": str(row.get("reasoning_types", "frames")),
                "lang": "en",
                "question": row["Prompt"],
                "gold_answer": ans,
                "gold_answer_aliases": [ans],
                "reasoning_types": row.get("reasoning_types", ""),
                "gold_doc_titles": titles,
                "gold_decomposition": [],
            }
        )
        if len(frames_items) % 25 == 0:
            print(f"    FRAMES 進捗: {len(frames_items)}/{total_per_cat}")
    split_and_store(frames_items)

    fetcher.save()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "en_benchmark_1000.json").write_text(
        json.dumps(test_questions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "en_smoke_25.json").write_text(
        json.dumps(smoke_questions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "en_corpus.json").write_text(
        json.dumps(list(corpus_map.values()), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    from collections import Counter

    print(
        f"\n[完了] 本番Test: {len(test_questions)} 問 / API疎通テスト用: {len(smoke_questions)} 問 "
        f"/ 凍結英語コーパス: {len(corpus_map)} チャンク"
    )
    print("  Test トポロジー別:", dict(Counter(q["topology_type"] for q in test_questions)))
    print(
        "  Test MuSiQue内訳 :",
        dict(Counter(q["sub_topology"] for q in test_questions if q["source"] == "MuSiQue")),
    )


if __name__ == "__main__":
    build_english_benchmark(n_test_per_category=200, n_smoke_per_category=5, extra_distractor_docs=500)
