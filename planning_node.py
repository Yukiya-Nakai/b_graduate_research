from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

# ==========================================
# 1. 出力スキーマ (変更なし)
# ==========================================
class Objective(BaseModel):
    id: str = Field(..., description="目的の一意なID (例: obj_1)")
    description: str = Field(..., description="検索エージェントに割り当てる局所的な目的。")
    rationale: str = Field(..., description="なぜこの目的を抽出したかの推論プロセス")

class PlannerOutput(BaseModel):
    objectives: List[Objective] = Field(..., description="互いに重複しない目的のリスト")

# ==========================================
# 2. Ollama向けプロンプトの調整
# ==========================================
# ローカルモデルは指示を無視しやすいため、JSON出力のフォーマット指示を明示的に強めます。
PLANNER_SYSTEM_PROMPT = """あなたはマルチエージェントRAGシステムの優秀な「クエリ・プランナー」です。
ユーザーの複雑なクエリを分析し、複数の検索エージェントが並列で情報を収集するための「目的（Objectives）」に分割してください。

【厳格なルール】
1. 網羅性: 元のクエリの条件を見落とさない。
2. 忠実性: 元のクエリにない条件を捏造しない。
3. 直交性: 目的同士の重複を最小化する。

必ず指定されたJSONスキーマに完全に従って出力してください。JSONブロック以外の説明や挨拶は一切含めないでください。
"""

planner_prompt = ChatPromptTemplate.from_messages([
    ("system", PLANNER_SYSTEM_PROMPT),
    ("human", "【クエリ】\n{global_query}\n\n【Reviewerフィードバック】\n{reviewer_feedback}\n\n最適な目的リストをJSONで出力してください。")
])

# ==========================================
# 3. Ollama版 Planner Node
# ==========================================
def planner_node(state: dict):
    print(f"\n--- Planner Node (Ollama) (Loop: {state.get('loop_count', 0)}) ---")
    
    global_query = state["global_query"]
    reviewer_feedback = state.get("reviewer_feedback", "初回のためフィードバックなし。")
    
    # Ollamaモデルの初期化 (format="json" を指定するのがコツです)
    # Llama 3.1 8B などの Instruction Tuned モデルを推奨
    llm = ChatOllama(
        model="llama3.1:8b", 
        temperature=0.1,  # 構造化出力のため低めに設定
        format="json"     # OllamaにJSONモードを強制
    )
    
    # with_structured_output を使用してPydanticオブジェクトにパース
    structured_llm = llm.with_structured_output(PlannerOutput)
    
    chain = planner_prompt | structured_llm
    
    try:
        # 推論の実行
        result: PlannerOutput = chain.invoke({
            "global_query": global_query,
            "reviewer_feedback": reviewer_feedback
        })
        
        for obj in result.objectives:
            print(f"  - [{obj.id}]: {obj.description}")
            print(f"    (理由: {obj.rationale})")
            
        return {"objectives": result.objectives}
        
    except Exception as e:
        print(f"JSONパースエラーが発生しました: {e}")
        # ローカルLLMがフォーマットを崩した場合のフォールバック処理（今後の課題）
        raise e
