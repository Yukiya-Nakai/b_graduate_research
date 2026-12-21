from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from schemas import QueryPlan

# ==========================================
# 1. データセット定義（dataset_validator.py 互換）
# ==========================================

DomainType = Literal[
    "science_tech",
    "history_culture",
    "law_economics",
    "life_decision",
    "entertainment_news",
]

ChallengeType = Literal[
    "implicit_parallel",
    "asymmetric_serial",
    "order_inverted_dag",
    "hybrid_diamond_dag",
    "atomic_no_split",
]


class RequiredOutcome(BaseModel):
    req_id: str
    description: str
    is_implicit: bool = False


class MandatoryOrdering(BaseModel):
    before: str
    after: str
    reason: str = ""


class EvalConstraints(BaseModel):
    ideal_task_count_range: Tuple[int, int]
    ideal_critical_path_length: int
    required_outcomes: List[RequiredOutcome]
    mandatory_ordering: List[MandatoryOrdering] = Field(default_factory=list)
    parallelizable_pairs: List[Tuple[str, str]] = Field(default_factory=list)


class CaseStudyNotes(BaseModel):
    trap_point: str
    target_contrast: List[str] = Field(default_factory=list)


class BenchmarkSample(BaseModel):
    sample_id: str
    domain: DomainType
    challenge_type: ChallengeType
    input_query: str
    reference_plan: QueryPlan
    eval_constraints: EvalConstraints
    author_verification_note: Optional[str] = None
    case_study_notes: Optional[CaseStudyNotes] = None


# ==========================================
# 2. ルーティング出力・アライメント定義
# ==========================================

class GeneratedPlanRecord(BaseModel):
    sample_id: str
    model_name: str
    strategy_name: str
    input_query: str
    generated_plan: QueryPlan
    latency_sec: float = 0.0


class TaskAlignment(BaseModel):
    task_id: str = Field(description="task_id from Predicted Tasks")
    matched_req_ids: List[str] = Field(
        default_factory=list,
        description="List of req_ids substantively satisfied by this subtask, or [] if none.",
    )
    rationale: str = Field(description="Brief justification for the mapping decision.")


class PlanAlignmentOutput(BaseModel):
    alignments: List[TaskAlignment]


# ==========================================
# 3. スリム化された評価メトリクス・集計スキーマ
# ==========================================

class SampleEvalMetrics(BaseModel):
    dag_valid: bool
    dag_error_reasons: List[str] = Field(default_factory=list)

    # 要件カバー（Node F1）
    outcome_precision: float
    outcome_recall: float
    outcome_f1: float
    implicit_outcome_recall: Optional[float] = None

    # 依存関係（Edge F1）
    edge_precision: float
    edge_recall: float
    edge_f1: float

    # 過剰分割
    pred_task_count: int
    is_over_decomposed: bool


class SampleEvalRecord(BaseModel):
    sample_id: str
    model_name: str
    strategy_name: str
    domain: DomainType
    challenge_type: ChallengeType
    generated_plan: QueryPlan
    alignment: PlanAlignmentOutput
    metrics: SampleEvalMetrics


class ModelStrategySummary(BaseModel):
    model_name: str
    strategy_name: str
    num_samples: int
    dag_valid_rate: float
    outcome_precision: float
    outcome_recall: float
    outcome_f1: float
    implicit_outcome_recall: float
    edge_precision: float
    edge_recall: float
    edge_f1: float
    over_decomposition_rate: float
    atomic_over_decomposition_rate: float  # atomic_no_split に限定した過剰分割率
    avg_task_count: float
    by_challenge_type: Dict[str, Dict[str, float]] = Field(default_factory=dict)
