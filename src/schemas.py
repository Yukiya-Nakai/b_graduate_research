from typing import Dict, List, Literal
from pydantic import BaseModel, Field
from typing import Any
from pydantic import BaseModel, model_validator


class Document(BaseModel):
    doc_id: str
    content: str


class SubTask(BaseModel):
    task_id: str = Field(description="小問題の固有識別子（例: 'task_1', 'step_1'）")
    sub_query: str = Field(description="後段の検索エージェントに渡す具体的な検索・推論クエリ（入力クエリと同じ言語）")
    dependencies: List[str] = Field(
        default_factory=list,
        description="このタスクの実行前に完了している必要があるtask_idのリスト。並列の場合は空配列 []",
    )
    expected_outcome: str = Field(
        description="この小問題で得られるべき具体的な情報の定義"
    )


class QueryPlan(BaseModel):
    plan_rationale: str = Field(description="この分割トポロジーを採用した理由と思考プロセス")
    tasks: List[SubTask] = Field(description="分割された小問題のリスト")


class RewrittenQueryOutput(BaseModel):
    needs_retrieval: bool = Field(
        description="外部検索が必要か（前段結果の計算・比較のみで完結する場合はFalse）"
    )
    resolved_query: str = Field(
        description="前段タスクの結果を反映して未知の変数を具体化した検索・実行クエリ（入力クエリと同じ言語）"
    )
    
    @model_validator(mode="before")
    @classmethod
    def _normalize_key_typos(cls, data: Any) -> Any:
        if isinstance(data, dict) and "needs_retrieval" not in data and "needs_retrival" in data:
            data = dict(data)
            data["needs_retrieval"] = data.pop("needs_retrival")
        return data
    


class WorkerExtractionOutput(BaseModel):
    status: Literal["SUCCESS", "INSUFFICIENT_INFO"] = Field(
        description="取得文書および前段結果からexpected_outcomeを満たす情報が得られたか"
    )
    answer: str = Field(
        description="文書のみを根拠とした簡潔な回答。情報不足の場合は 'INSUFFICIENT_INFO' と記載"
    )
    used_doc_ids: List[str] = Field(
        default_factory=list,
        description="回答の根拠として使用したドキュメントIDのリスト",
    )
    missing_reason: str = Field(
        default="",
        description="INSUFFICIENT_INFOの場合、何が不足していたかの簡潔な理由",
    )
    
    @model_validator(mode="before")
    @classmethod
    def _normalize_worker_output(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned = {}
        for k, v in data.items():
            # ':status' のようなキー先頭/末尾の余計な記号を除去
            nk = k.strip().lstrip(":") if isinstance(k, str) else k
            cleaned[nk] = v

        # status='NOT_FOUND' 等を 'INSUFFICIENT_INFO' へ正規化
        st = cleaned.get("status")
        if isinstance(st, str) and st.strip().upper() in ("NOT_FOUND", "INSUFFICIENT", "FAILED"):
            cleaned["status"] = "INSUFFICIENT_INFO"

        # used_doc_ids 内の int 等を文字列へ変換
        uds = cleaned.get("used_doc_ids")
        if isinstance(uds, list):
            cleaned["used_doc_ids"] = [str(x) for x in uds if x is not None]
        elif uds is not None and not isinstance(uds, list):
            cleaned["used_doc_ids"] = [str(uds)]

        return cleaned


class TaskExecutionResult(BaseModel):
    task_id: str
    assigned_agent_id: str
    execution_time_sec: float
    original_sub_query: str
    resolved_query: str
    status: Literal["SUCCESS", "INSUFFICIENT_INFO", "DEPENDENCY_FAILED"]
    answer: str
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    used_doc_ids: List[str] = Field(default_factory=list)
    missing_reason: str = ""


class FinalAnswerOutput(BaseModel):
    is_sufficient: bool = Field(
        description="検索エージェント群の報告だけで元の質問に十分回答できたか"
    )
    reasoning_process: str = Field(
        description="各サブタスクの結果をどのように統合・検証して最終回答を導いたかの詳細な思考過程"
    )
    final_answer: str = Field(
        description=(
            "元の質問に対する極力簡潔な最終回答（単語・固有名詞・数値・Yes/Noのみ。前置きや解説文は一切含めない。"
            "入力クエリと同じ言語。情報不足で回答不能な場合は 'INSUFFICIENT_INFO' と記載）"
        )
    )
    supporting_task_ids: List[str] = Field(
        default_factory=list,
        description="最終回答の根拠として採用したtask_idのリスト",
    )


class StrategyExperimentResult(BaseModel):
    question_id: str = ""
    source: str = ""
    topology_type: str = ""
    gold_answer: str = ""
    gold_answer_aliases: List[str] = Field(default_factory=list)
    gold_doc_titles: List[str] = Field(default_factory=list)
    strategy_name: str
    core_model: str = ""
    worker_model: str = ""
    original_query: str
    query_plan: QueryPlan
    task_results: Dict[str, TaskExecutionResult]
    final_output: FinalAnswerOutput
    total_time_sec: float
