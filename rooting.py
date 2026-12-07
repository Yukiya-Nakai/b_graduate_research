import os
import json
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import time

# ---------------------------------------------------------
# 1. 出力スキーマ（DAGノードの定義）
# ---------------------------------------------------------
class SubTask(BaseModel):
    task_id: str = Field(description="小問題の固有識別子（例: 'step_1', 'task_A'）")
    sub_query: str = Field(description="後段のエージェントに渡す具体的な検索・推論クエリ")
    dependencies: List[str] = Field(
        default_factory=list, 
        description="このタスクの実行前に完了している必要があるtask_idのリスト．並列の場合は空配列．"
    )
    expected_outcome: str = Field(
        description="この小問題で得られるべき具体的な情報の定義．検索失敗時のバックトラッキング判定に使用．"
    )

class QueryPlan(BaseModel):
    plan_rationale: str = Field(description="この分割トポロジーを採用した理由と思考プロセス")
    tasks: List[SubTask] = Field(description="分割された小問題のリスト")

# ---------------------------------------------------------
# 2-A. 実行エンジン (Google AI API / Gemini)
# ---------------------------------------------------------
import google.generativeai as genai

load_dotenv()

# APIキーは環境変数 GEMINI_API_KEY から取得する前提
genai.configure(api_key=os.environ.get("GEMINI_API_KEY_ROOTING"))

def generate_query_plan_gemini(query: str, system_prompt: str, model_name: str = "gemini-3.1-flash-lite") -> QueryPlan:
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system_prompt
    )
    response = model.generate_content(
        f"入力クエリ: {query}",
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            response_schema=QueryPlan,
            temperature=0.0
        )
    )
    # GeminiのJSON出力をPydanticモデルにパース
    return QueryPlan.model_validate_json(response.text)

# ---------------------------------------------------------
# 2-B. 実行エンジン (Ollama ローカル推論)
# ---------------------------------------------------------
import ollama

def generate_query_plan_ollama(query: str, system_prompt: str, model_name: str = "llama3.1") -> QueryPlan:
    # Ollama Python client (v0.3.0以降) の format 引数でJSON Schemaを強制
    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"入力クエリ: {query}"}
        ],
        format=QueryPlan.model_json_schema(),
        options={"temperature": 0.0}
    )
    # OllamaのJSON出力をPydanticモデルにパース
    return QueryPlan.model_validate_json(response['message']['content'])

# ① 機械的 × 並列分割（Mechanical Parallel）
PROMPT_MECHANICAL_PARALLEL = """
あなたは構文解析に基づくクエリルーターである．
入力されたクエリをテキストの表層的な構成要素（固有名詞，独立した条件句，個別の質問文）ごとに機械的に分割せよ．

【厳格な制約事項】
1. テキストに出現する要素をそのまま抽出して分割すること．
2. すべての小問題は完全に独立して並列実行されるものとする．
3. `dependencies` リストは，すべてのSubTaskにおいて必ず空配列 `[]` に設定すること．
"""

# ② 機械的 × 直列分割（Mechanical Serial）
PROMPT_MECHANICAL_SERIAL = """
あなたはテキストの記述順序に従うシーケンシャルなクエリルーターである．
入力されたクエリを，文章の前から後ろへと順番にチャンク（意味の区切り）ごとに分割せよ．

【厳格な制約事項】
1. テキストの出現順にタスクを生成すること．
2. 前のチャンクの処理が完了しなければ，次のチャンクの処理に進めない「直列（Waterfall）」構造とすること．
3. n番目のSubTaskの `dependencies` には，必ず(n-1)番目の `task_id` を含めること（1番目のタスクのみ空配列）．
"""

# ③ 目的指向 × 並列分割（Goal-Oriented Parallel）
PROMPT_GOAL_PARALLEL = """
あなたは目的逆算型の高度なクエリルーターである．
入力クエリの「最終的に達成すべき目的」を推論し，その目的を達成するために必要な情報要素（中間課題）をMECE（モレなくダブりなく）に洗い出せ．

【厳格な制約事項】
1. 洗い出した中間課題は，それぞれが独立して検索可能な「トピック」として分割すること．
2. 複雑な条件は，互いに依存しない並列な検索クエリに落とし込むこと．
3. 全てのタスクは同時並行で実行されるため，`dependencies` リストは必ず空配列 `[]` に設定すること．
"""

# ④ 目的指向 × 直列分割（Goal-Oriented Serial / Epistemic Planning）
PROMPT_GOAL_SERIAL = """
あなたは情報の非対称性を考慮して探索計画を立てる，最高峰の認識的プランナー（Epistemic Planner）である．
入力クエリの最終目的から逆算し，それを達成するための最短かつ無駄のない小問題ネットワーク（DAG）を構築せよ．

【厳格な制約事項】
1. 「情報Aが得られなければ，情報Bの検索クエリ自体が構築できない」という論理的な依存関係を厳密に推論すること．
2. 依存関係がある場合は，後段のSubTaskの `dependencies` に前段の `task_id` を正確に指定すること．
3. 依存関係がない（並列に検索可能な）タスクは `dependencies` を空配列とし，直列と並列が混在する最適化されたグラフを構築すること．
4. `expected_outcome` には，後段のタスクが依存する具体的な情報要件を明確に言語化すること．
"""

if __name__ == "__main__":
    # テスト用の複雑なクエリ（複数条件，比較，算術推論を含む）
    test_query = "2022年度のAppleの粗利益率（Gross Margin）を計算し，前年度（2021年度）と比較して改善したか悪化したか教えてください．"

    # 4つの分割方針を辞書にまとめる
    strategies = {
        "1. 機械的 × 並列 (Mechanical Parallel)": PROMPT_MECHANICAL_PARALLEL,
        "2. 機械的 × 直列 (Mechanical Serial)": PROMPT_MECHANICAL_SERIAL,
        "3. 目的指向 × 並列 (Goal-Oriented Parallel)": PROMPT_GOAL_PARALLEL,
        "4. 目的指向 × 直列 (Goal-Oriented Serial)": PROMPT_GOAL_SERIAL
    }

    print(f"=== クエリ分割ルーティングテスト ===\n入力クエリ: {test_query}\n")

    for strategy_name, system_prompt in strategies.items():
        print(f"\n{'='*60}")
        print(f"🚀 実行方針: {strategy_name}")
        print(f"{'='*60}")

        try:
            # TODO: ローカルテスト時は generate_query_plan_ollama に切り替え
            # 例: plan = generate_query_plan_ollama(query=test_query, system_prompt=system_prompt, model_name="llama3.1")
            
            plan = generate_query_plan_gemini(
                query=test_query, 
                system_prompt=system_prompt, 
                model_name="gemini-3.1-flash-lite"
            )

            print(f"【推論理由 (Rationale)】\n{plan.plan_rationale}\n")
            print("【分割された小問題 (Task DAG)】")

            for task in plan.tasks:
                print(f"  🔹 Task ID : {task.task_id}")
                print(f"     Query   : {task.sub_query}")
                print(f"     Depends : {task.dependencies}")
                print(f"     Outcome : {task.expected_outcome}")
                print("     " + "-"*45)

        except Exception as e:
            print(f"実行エラー: {e}")
            
        time.sleep(60)
