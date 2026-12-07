import asyncio
import time
from typing import Dict, List

from llm_client import StatelessLLMClient
from retriever import BaseRetriever
from schemas import (
    Document,
    FinalAnswerOutput,
    QueryPlan,
    RewrittenQueryOutput,
    SubTask,
    TaskExecutionResult,
    WorkerExtractionOutput,
)

PROMPT_RESOLVE_QUERY = """あなたはマルチエージェントRAGのクエリ解決モジュールである。
前段タスクの実行結果を踏まえ、現在のサブクエリに含まれる参照や未知の変数を具体的な検索クエリへ書き換えよ。
現在のサブクエリが「前段タスクの結果を使った計算や比較のみで完結し、新たな文書検索が不要」な場合は needs_retrieval=False とせよ。
なお、出力する `resolved_query` は必ず現在のサブクエリと同じ言語で記述すること。"""

PROMPT_STRICT_WORKER = """あなたは厳格な根拠付け（Strict Grounding）を行う検索抽出エージェントである。
以下のルールを絶対に遵守せよ。
1. 提供された【取得文書】および【前段タスクの結果】に記載された事実のみを用いて回答すること。
2. 自身の事前学習知識による補完・推測は一切禁止する。
3. 【期待される結果（expected_outcome）】を満たす十分な根拠が与えられた情報内に存在しない場合は、無理に答えず必ず status="INSUFFICIENT_INFO" を返すこと。
4. 回答（answer）は実行クエリと同じ言語で、必要な事実のみを簡潔に記述すること。"""

PROMPT_SYNTHESIZER = """あなたはマルチエージェントRAGシステムの最終回答統合エージェント（Synthesizer）である。
複数の検索エージェントから報告されたサブタスクの実行結果のみを根拠として、元のユーザークエリに対する最終回答を作成せよ。

【厳格な制約事項】
1. 検索エージェントの報告に含まれない事実を自身の事前学習知識で補完・推測することは絶対に禁止する。
2. 重要なサブタスクが INSUFFICIENT_INFO または DEPENDENCY_FAILED となっており最終結論を出せない場合は、推測せず is_sufficient=False とし、final_answer に "INSUFFICIENT_INFO" と出力すること。
3. 複数エージェントの報告に矛盾がある場合は、根拠文書ID（used_doc_ids）を踏まえて reasoning_process で整理すること。
4. 思考過程や根拠の説明はすべて `reasoning_process` に書き、`final_answer` には元の質問への直接的な短答（固有名詞・数値・日付・Yes/No など最小限の語句のみ）を入力クエリと同じ言語で出力すること。前置きや文章化は禁止する。"""


class SearchWorkerAgent:  # 1つのSubTaskを受け取って検索・抽出を行う固定検索エージェント
    def __init__(  # コンストラクタ：エージェント固有ID・Retriever・LLMクライアントを注入
        self,
        agent_id: str,  # エージェントの識別名（例: "search_agent_1"）
        retriever: BaseRetriever,  # 固定ローカルコーパス検索器
        llm_client: StatelessLLMClient,  # 抽出に使う軽量LLMクライアント
        top_k: int = 3,  # 1回の検索で取得する文書数
    ):
        self.agent_id = agent_id  # ログ追跡用のエージェントIDを保持
        self.retriever = retriever  # 検索器を保持
        self.llm = llm_client  # LLMクライアントを保持
        self.top_k = top_k  # 取得文書数を保持

    async def execute_task(  # 割り当てられた1つのSubTaskを非同期実行するメソッド
        self,
        task: SubTask,  # 実行対象のサブタスク定義
        parent_results: Dict[str, TaskExecutionResult],  # 依存先（前段）タスクのみの実行結果辞書
    ) -> TaskExecutionResult:
        start_time = time.perf_counter()  # 処理時間計測の開始時刻を記録
        needs_retrieval = True  # デフォルトではローカル検索を実行する設定
        resolved_query = task.sub_query  # デフォルトでは元のサブクエリをそのまま使用
        parent_context_str = "なし（独立タスク）"  # 並列タスク時の前段コンテキスト表記

        if task.dependencies:  # 依存関係がある（直列）タスクの場合のみ前段処理を行う
            # 依存先タスクの中に1つでも SUCCESS 以外（失敗・不足）がないか確認
            failed_parents = [
                pid for pid in task.dependencies
                if parent_results[pid].status != "SUCCESS"
            ]
            if failed_parents:  # 前段が失敗している場合は連鎖失敗として即時終了（無駄なAPI消費を防ぐ）
                return TaskExecutionResult(
                    task_id=task.task_id,  # タスクID
                    assigned_agent_id=self.agent_id,  # 担当エージェントID
                    execution_time_sec=round(time.perf_counter() - start_time, 3),  # 経過時間
                    original_sub_query=task.sub_query,  # 元クエリ
                    resolved_query=task.sub_query,  # 未解決のまま記録
                    status="DEPENDENCY_FAILED",  # 連鎖失敗ステータスを記録
                    answer="DEPENDENCY_FAILED",  # 回答欄にも失敗を明記
                    missing_reason=f"前段タスクの失敗により実行不可: {failed_parents}",  # 原因の親IDを記録
                )

            # 依存先タスクの質問と回答をコンテキスト文字列へ整形
            parent_context_str = "\n".join(
                f"- [{pid}] クエリ: {parent_results[pid].resolved_query}\n  結果: {parent_results[pid].answer}"
                for pid in task.dependencies
            )
            # クエリ書き換えモジュールに渡すユーザープロンプトを組み立て
            resolve_prompt = (
                f"【前段タスクの結果】\n{parent_context_str}\n\n"
                f"【現在のサブクエリ】\n{task.sub_query}\n\n"
                f"【期待される結果】\n{task.expected_outcome}"
            )
            # 前段結果を踏まえて検索要否の判定と変数解決をLLMへ依頼
            rewritten = await self.llm.call_structured(
                PROMPT_RESOLVE_QUERY, resolve_prompt, RewrittenQueryOutput
            )
            needs_retrieval = rewritten.needs_retrieval  # 新規検索が必要かの判定結果を反映
            resolved_query = rewritten.resolved_query  # 変数解決後のクエリを反映

        retrieved_docs: List[Document] = []  # 取得文書リストを初期化
        if needs_retrieval:  # 文書検索が必要なタスクの場合
            # 同期メソッドのretrieveを別スレッドで実行し、他エージェントの並列動作をブロックしない
            retrieved_docs = await asyncio.to_thread(
                self.retriever.retrieve, resolved_query, self.top_k
            )

        # 取得した文書群をDocID付きテキストへ整形（0件時は明示メッセージ）
        docs_str = (
            "\n\n".join(f"[DocID: {d.doc_id}]\n{d.content}" for d in retrieved_docs)
            if retrieved_docs else "（該当文書なし）"
        )

        # Strict Grounding 抽出エージェントへ渡す入力を組み立て
        worker_prompt = (
            f"【実行クエリ】\n{resolved_query}\n\n"
            f"【期待される結果（expected_outcome）】\n{task.expected_outcome}\n\n"
            f"【前段タスクの結果】\n{parent_context_str}\n\n"
            f"【取得文書】\n{docs_str}"
        )
        # 取得文書と前段結果のみを根拠として回答を抽出
        extraction = await self.llm.call_structured(
            PROMPT_STRICT_WORKER, worker_prompt, WorkerExtractionOutput
        )

        # すべてのメタ情報と抽出結果を TaskExecutionResult にまとめて返却
        return TaskExecutionResult(
            task_id=task.task_id,  # タスクID
            assigned_agent_id=self.agent_id,  # 担当エージェントID
            execution_time_sec=round(time.perf_counter() - start_time, 3),  # 所要秒数
            original_sub_query=task.sub_query,  # 分割時の元クエリ
            resolved_query=resolved_query,  # 実際に実行したクエリ
            status=extraction.status,  # SUCCESS または INSUFFICIENT_INFO
            answer=extraction.answer,  # 抽出された回答
            retrieved_doc_ids=[d.doc_id for d in retrieved_docs],  # 検索ヒットした全文書ID
            used_doc_ids=extraction.used_doc_ids,  # 回答の根拠に採用した文書ID
            missing_reason=extraction.missing_reason,  # 不足時の理由
        )


class SynthesizerAgent:  # 外部検索を持たず、複数Workerの報告を統合して最終回答を作るエージェント
    def __init__(self, llm_client: StatelessLLMClient):  # ルーターと同一モデル設定のクライアントを受け取る
        self.llm = llm_client  # 統合推論に使用するクライアントを保持

    async def synthesize(  # 全タスクの実行結果を受け取り最終回答を非同期生成するメソッド
        self,
        original_query: str,  # 元のユーザークエリ
        plan: QueryPlan,  # ルーターが立てた分割計画
        execution_results: Dict[str, TaskExecutionResult],  # 全タスクの実行ログ辞書
    ) -> FinalAnswerOutput:
        reports = []  # 各サブタスクの報告文を格納するリスト
        for task in plan.tasks:  # DAG計画の定義順に各タスクの報告を整形
            res = execution_results[task.task_id]  # 対応する実行結果を取得
            reports.append(  # 根拠文書ID・担当エージェント・ステータスを含めてMarkdown形式で追加
                f"### Task ID: {res.task_id} (担当: {res.assigned_agent_id})\n"
                f"- 元のサブクエリ: {res.original_sub_query}\n"
                f"- 実行クエリ: {res.resolved_query}\n"
                f"- ステータス: {res.status}\n"
                f"- 回答: {res.answer}\n"
                f"- 根拠文書ID: {res.used_doc_ids}\n"
                f"- 失敗・不足理由: {res.missing_reason or 'なし'}"
            )

        # 元の質問・分割意図・全エージェント報告を結合して統合用プロンプトを作成
        user_prompt = (
            f"【元のユーザークエリ】\n{original_query}\n\n"
            f"【ルーティング計画の意図】\n{plan.plan_rationale}\n\n"
            f"【各検索エージェントからの実行報告】\n" + "\n\n".join(reports)
        )

        # FinalAnswerOutput スキーマ準拠で最終回答を生成して返却
        return await self.llm.call_structured(
            PROMPT_SYNTHESIZER, user_prompt, FinalAnswerOutput
        )
