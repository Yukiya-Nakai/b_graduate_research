# コーパス変更検知（キャッシュの整合性確認）に使うSHA-256ハッシュライブラリ
import hashlib
# 凍結コーパスJSONを読み込む標準ライブラリ
import json
# SimpleBM25Retriever の IDF 計算用
import math
# 日英ハイブリッドトークナイザ用の正規表現ライブラリ
import re
# 抽象基底クラス用
from abc import ABC, abstractmethod
# 語彙頻度カウント用
from collections import Counter
# キャッシュファイル管理用Path
from pathlib import Path
# 型ヒント用
from typing import Dict, List, Optional, Tuple

# 正規化済みDenseベクトルの高速内積計算・キャッシュ保存に使うNumPy
import numpy as np
# 本番BM25検索ライブラリ（rank-bm25）
from rank_bm25 import BM25Okapi
# BGE-M3 などのDense埋め込みモデルをローカルGPUで動かすライブラリ
from sentence_transformers import SentenceTransformer

# 共通の文書スキーマをインポート
from schemas import Document


class BaseRetriever(ABC):  # すべてのRetrieverが実装すべき共通インターフェース
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        pass


def tokenize_multilingual(text: str) -> List[str]:
    """
    英語と日本語の両方を外部形態素解析器なしで安定処理するBM25用トークナイザ。
    英語は小文字単語単位、日本語（ひらがな・カタカナ・漢字）は文字2-gramへ分解する。
    """
    text_lower = text.lower()  # 大文字小文字を統一
    en_tokens = re.findall(r"[a-z0-9]+", text_lower)  # 英数字トークンを抽出
    jp_chars = re.findall(r"[ぁ-んァ-ヶ一-龥]", text_lower)  # 日本語文字を抽出
    jp_bigrams = [jp_chars[i] + jp_chars[i + 1] for i in range(len(jp_chars) - 1)]  # 2-gram生成
    # 1文字だけの日本語クエリ対策として1文字もフォールバック保持
    if len(jp_chars) == 1:
        jp_bigrams = jp_chars
    return en_tokens + jp_bigrams


def load_frozen_corpus(json_path: str | Path) -> List[Document]:
    """dataset_builder.py が凍結したコーパスJSONを Document リストとして読み込むヘルパー。"""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return [Document(**item) for item in raw]


class HybridRRFRetriever(BaseRetriever):
    """
    本番実験用の固定ローカルハイブリッド検索器（BM25 + Dense + Reciprocal Rank Fusion）。
    機械的分割（表層語彙に強い）と目的指向分割（言い換え・意味検索に強い）の双方を公平に評価する。
    """

    def __init__(
        self,
        documents: List[Document],  # 検索対象の凍結コーパス文書リスト
        embedding_model_name: str = "BAAI/bge-m3",  # 日英両対応のマルチリンガル埋め込みモデル
        cache_dir: str | Path = "data/index_cache",  # 埋め込みベクトル(.npy)のディスクキャッシュ先
        index_name: str = "default",  # 英語用("en")・日本語用("ja")でキャッシュを分離するための名前
        rrf_k: int = 60,  # RRFの平滑化定数（情報検索の標準値60）
        candidate_multiplier: int = 10,  # RRF統合前にBM25/Dense各々から集める候補倍率（例: top_k*10件）
        batch_size: int = 32,  # GPUでの埋め込み計算バッチサイズ（12GB VRAMなら16~32が安全）
        device: Optional[str] = None,  # "cuda" / "cpu"（Noneなら自動判定）
    ):
        if not documents:
            raise ValueError("コーパスが空です。")

        self.documents = documents  # 文書リストを保持
        self.rrf_k = rrf_k  # RRF定数を保持
        self.candidate_multiplier = candidate_multiplier  # 候補倍率を保持
        self.embedding_model_name = embedding_model_name  # モデル名を保持

        # 1. BM25インデックスを構築（数万チャンクでも数秒で完了）
        tokenized_corpus = [tokenize_multilingual(doc.content) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Dense埋め込みモデルをロード（RTX 3060等のCUDA GPUがあれば自動活用）
        self.embedder = SentenceTransformer(embedding_model_name, device=device)

        # 3. 埋め込み行列のキャッシュ有無を確認し、無ければ計算してディスク保存
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        corpus_sig = self._compute_corpus_signature(documents, embedding_model_name)
        emb_path = cache_root / f"{index_name}_{corpus_sig}.npy"

        if emb_path.exists():  # 同一コーパス・同一モデルのキャッシュがあれば即ロード
            print(f"[Retriever] キャッシュから埋め込み行列をロード: {emb_path}")
            self.doc_embeddings = np.load(emb_path)
        else:  # 初回のみ全チャンクをL2正規化付きでエンコードして保存
            print(f"[Retriever] {len(documents)} チャンクを {embedding_model_name} でエンコード中...")
            texts = [doc.content for doc in documents]
            embeddings = self.embedder.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,  # L2正規化により内積＝コサイン類似度にする
                show_progress_bar=True,
                convert_to_numpy=True,
            ).astype(np.float32)  # メモリ節約のためfloat32で保持
            np.save(emb_path, embeddings)  # 次回起動高速化のため保存
            self.doc_embeddings = embeddings
            print(f"[Retriever] 埋め込みキャッシュを保存完了: {emb_path}")

    @staticmethod
    def _compute_corpus_signature(documents: List[Document], model_name: str) -> str:
        """コーパス内容とモデル名から12桁ハッシュを生成し、コーパス更新時の古いキャッシュ誤用を防ぐ。"""
        h = hashlib.sha256()
        h.update(model_name.encode("utf-8"))
        for doc in documents:
            h.update(doc.doc_id.encode("utf-8"))
            h.update(str(len(doc.content)).encode("utf-8"))
        return h.hexdigest()[:12]

    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        """BM25順位とDenseコサイン類似度順位をRRFで統合し、上位 top_k 文書を返却する。"""
        n_docs = len(self.documents)
        # 各手法から取得する中間候補数（最低20件、最大でも総文書数）
        n_candidates = min(n_docs, max(20, top_k * self.candidate_multiplier))

        # --- A. BM25 検索（語彙一致） ---
        q_tokens = tokenize_multilingual(query)
        bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        # スコア上位 n_candidates 件のインデックスを降順取得
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:n_candidates]

        # --- B. Dense 検索（意味一致：正規化済みベクトルの内積） ---
        q_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0].astype(np.float32)
        dense_scores = self.doc_embeddings @ q_vec  # 全文書とのコサイン類似度を一括計算
        dense_top_indices = np.argsort(dense_scores)[::-1][:n_candidates]

        # --- C. Reciprocal Rank Fusion (RRF) 統合 ---
        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_top_indices, start=1):  # BM25の順位（1-indexed）を加算
            if bm25_scores[idx] > 0:  # 1語も一致しない文書（スコア0）はBM25寄与を与えない
                idx_int = int(idx)
                rrf_scores[idx_int] = rrf_scores.get(idx_int, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, idx in enumerate(dense_top_indices, start=1):  # Denseの順位（1-indexed）を加算
            idx_int = int(idx)
            rrf_scores[idx_int] = rrf_scores.get(idx_int, 0.0) + 1.0 / (self.rrf_k + rank)

        # RRFスコア降順で上位 top_k 件のインデックスを選出
        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        return [self.documents[i] for i in ranked_indices]


class SimpleBM25Retriever(BaseRetriever):
    """既存の極小モックテストとの後方互換用（外部パッケージ不要）"""

    def __init__(self, documents: List[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [tokenize_multilingual(d.content) for d in documents]
        self.doc_freqs = Counter()
        for tokens in self.tokenized_docs:
            for t in set(tokens):
                self.doc_freqs[t] += 1
        self.avg_dl = (
            sum(len(t) for t in self.tokenized_docs) / len(self.tokenized_docs)
            if self.tokenized_docs else 1.0
        )

    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        q_tokens = tokenize_multilingual(query)
        n_docs = len(self.documents)
        scores: List[Tuple[float, Document]] = []
        for doc, doc_tokens in zip(self.documents, self.tokenized_docs):
            tf = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                df = self.doc_freqs[qt]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                num = tf[qt] * (self.k1 + 1)
                den = tf[qt] + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (num / den)
            scores.append((score, doc))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scores[:top_k] if score > 0]
