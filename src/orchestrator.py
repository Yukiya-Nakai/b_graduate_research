# 非同期キュー・タスク生成・完了待機を行うasyncioをインポート
import asyncio
# 型ヒント用（辞書、リスト）をインポート
from typing import Dict, List

# 制御対象となる検索エージェントクラスをインポート
from agents import SearchWorkerAgent
# DAG計画・タスク・実行結果のスキーマをインポート
from schemas import QueryPlan, SubTask, TaskExecutionResult


class MultiAgentDAGOrchestrator:  # 複数の検索エージェントを並列管理しDAGを実行する制御クラス
    def __init__(  # コンストラクタ：稼働させる検索エージェント群を登録
        self,
        search_agents: List[SearchWorkerAgent],  # 並列稼働させる検索エージェントのリスト（例：5体）
        verbose: bool = True,  # ディスパッチ・完了ログを標準出力に表示するかのフラグ
    ):
        if not search_agents:  # エージェントが0体の場合は実行不能なためエラー
            raise ValueError("少なくとも1体の検索エージェントが必要です。")
        self.search_agents = search_agents  # 検索エージェント群を保持
        self.verbose = verbose  # ログ出力フラグを保持

    async def execute_plan(self, plan: QueryPlan) -> Dict[str, TaskExecutionResult]:  # DAG計画全体を実行
        # 待機中の検索エージェントを管理する非同期FIFOキューを作成
        agent_pool: asyncio.Queue[SearchWorkerAgent] = asyncio.Queue()
        for agent in self.search_agents:  # 登録された全エージェント（5体）をプールへ投入
            agent_pool.put_nowait(agent)

        pending: Dict[str, SubTask] = {t.task_id: t for t in plan.tasks}  # 未着手タスクの辞書
        running: Dict[asyncio.Task, str] = {}  # 現在実行中の asyncio.Task -> task_id の対応辞書
        results: Dict[str, TaskExecutionResult] = {}  # 完了済み task_id -> 実行結果 の辞書

        async def _run_on_agent(  # 1体のエージェントにタスクを実行させ、完了後に必ずプールへ戻す内部関数
            agent: SearchWorkerAgent,  # 割り当てられた検索エージェント
            task: SubTask,  # 担当するサブタスク
            parent_results: Dict[str, TaskExecutionResult],  # このタスクが依存する前段結果のみ
        ) -> TaskExecutionResult:
            try:
                if self.verbose:  # ログ有効時、どのエージェントへ割り当てたかを表示
                    print(f"    [Dispatch] {task.task_id} -> {agent.agent_id} (deps={task.dependencies})")
                # エージェントにタスクを実行させ結果を待機
                res = await agent.execute_task(task, parent_results)
                if self.verbose:  # ログ有効時、完了ステータスと所要時間を表示
                    print(f"    [Finished] {task.task_id} <- {agent.agent_id} ({res.status}, {res.execution_time_sec}s)")
                return res  # 実行結果を返却
            finally:  # 正常終了・例外発生のどちらでも必ずエージェントを空きプールへ返却
                agent_pool.put_nowait(agent)

        while pending or running:  # 未着手または実行中のタスクが残っている間ループ継続
            # 未着手タスクのうち、すべての依存先IDがすでに results に揃っているタスクを抽出
            ready_tasks = [
                task for task in pending.values()
                if all(dep in results for dep in task.dependencies)
            ]

            # 実行可能なタスクも現在実行中のタスクも無い＝DAGの循環参照や不正ID参照（デッドロック）
            if not ready_tasks and not running:
                for tid, task in pending.items():  # 残っている全タスクを構造エラーとして記録
                    # 存在しない、または未解決の依存ID一覧を特定
                    missing_deps = [d for d in task.dependencies if d not in results]
                    results[tid] = TaskExecutionResult(
                        task_id=tid,  # タスクID
                        assigned_agent_id="NONE",  # 未割り当てのためNONE
                        execution_time_sec=0.0,  # 未実行のため0秒
                        original_sub_query=task.sub_query,  # 元クエリ
                        resolved_query=task.sub_query,  # 未解決
                        status="DEPENDENCY_FAILED",  # 構造異常による失敗として記録
                        answer="DEPENDENCY_FAILED",  # 回答欄にも失敗を明記
                        missing_reason=f"DAG構造エラー（循環参照または不正な依存ID: {missing_deps}）",
                    )
                break  # デッドロック処理完了後にループを抜ける

            # 実行可能なタスクを、空きエージェントが残っている限り即座に並列起動
            for task in ready_tasks:
                if agent_pool.empty():  # 5体すべて稼働中なら一旦割り当てを打ち切り、完了待ちへ
                    break
                agent = agent_pool.get_nowait()  # プールから空きエージェントを1体取り出す
                # 情報リークを防ぐため、このタスクの dependencies に含まれる親の結果だけを抽出
                parent_subset = {dep: results[dep] for dep in task.dependencies}
                del pending[task.task_id]  # 未着手リストから削除
                # 非同期タスクを生成してバックグラウンドで即座に並列実行を開始
                coro_task = asyncio.create_task(_run_on_agent(agent, task, parent_subset))
                running[coro_task] = task.task_id  # 実行中マップへ登録

            if running:  # 1つ以上のタスクが実行中なら、いずれか1体が終わるまでイベント待機
                done, _ = await asyncio.wait(
                    running.keys(),  # 監視対象の実行中タスク集合
                    return_when=asyncio.FIRST_COMPLETED,  # 1体でも完了したら即座に制御を戻す
                )
                for done_task in done:  # 完了したタスクの結果を回収
                    tid = running.pop(done_task)  # 実行中マップから取り除く
                    results[tid] = done_task.result()  # 完了結果を results に格納（次ループで子タスクが解放される）

        return results  # 全タスクの実行結果辞書を返却
