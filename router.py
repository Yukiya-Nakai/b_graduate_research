from typing import Dict
from llm_client import StatelessLLMClient
from schemas import QueryPlan

LANG_RULE = "※出力する `sub_query` および `expected_outcome` は、必ず入力クエリと同じ言語（英語の質問なら英語、日本語の質問なら日本語）で記述すること。"

PROMPT_MECHANICAL_PARALLEL = f"""あなたは構文解析に基づくクエリルーターである。
入力されたクエリをテキストの表層的な構成要素（固有名詞、独立した条件句、個別の質問文）ごとに機械的に分割せよ。

【厳格な制約事項】
1. 目的からの逆算（意味的な推論や必要な中間指標への分解）は絶対に行わず、テキストに出現する要素をそのまま抽出して分割すること。
2. すべての小問題は完全に独立して並列実行されるものとする。
3. `dependencies` リストは、すべてのSubTaskにおいて必ず空配列 `[]` に設定すること。
4. {LANG_RULE}"""

PROMPT_MECHANICAL_SERIAL = f"""あなたはテキストの記述順序に従うシーケンシャルなクエリルーターである。
入力されたクエリを、文章の前から後ろへと順番にチャンク（意味の区切り）ごとに分割せよ。

【厳格な制約事項】
1. 目的からの逆算は行わず、テキストの出現順にタスクを生成すること。
2. 前のチャンクの処理が完了しなければ次のチャンクの処理に進めない「直列（Waterfall）」構造とすること。
3. n番目のSubTaskの `dependencies` には、必ず (n-1) 番目の `task_id` を含めること（1番目のタスクのみ `[]`）。
4. {LANG_RULE}"""

PROMPT_GOAL_PARALLEL = f"""あなたは目的逆算型の高度なクエリルーターである。
入力クエリの「最終的に達成すべき目的」を推論し、その目的を達成するために必要な情報要素（中間課題）を網羅的に洗い出せ。

【厳格な制約事項】
1. 洗い出した中間課題は、それぞれが独立して検索可能な「トピック」として分割すること。
2. 複雑な条件は、互いに依存しない並列な検索クエリに落とし込むこと。
3. 全てのタスクは同時並行で実行されるため、`dependencies` リストは必ず空配列 `[]` に設定すること。
4. {LANG_RULE}"""

PROMPT_GOAL_SERIAL = f"""あなたは情報の非対称性を考慮して探索計画を立てる最高峰の認識的プランナー（Epistemic Planner）である。
入力クエリの最終目的から逆算し、それを達成するための最短かつ無駄のない小問題ネットワーク（DAG）を構築せよ。

【厳格な制約事項】
1. 「情報Aが得られなければ、情報Bの検索クエリや計算自体が構築できない」という論理的な依存関係を厳密に推論すること。
2. 依存関係がある場合は、後段のSubTaskの `dependencies` に前段の `task_id` を正確に指定すること。
3. 依存関係がない（並列に検索可能な）タスクは `dependencies` を空配列 `[]` とし、直列と並列が混在する最適なDAG構造を設計すること。
4. `expected_outcome` には、後段のタスクが依存する具体的な情報要件を明確に言語化すること。
5. {LANG_RULE}"""

ROUTING_STRATEGIES: Dict[str, str] = {
    "mechanical_parallel": PROMPT_MECHANICAL_PARALLEL,
    "mechanical_serial": PROMPT_MECHANICAL_SERIAL,
    "goal_parallel": PROMPT_GOAL_PARALLEL,
    "goal_serial": PROMPT_GOAL_SERIAL,
}


class RoutingAgent:
    def __init__(self, llm_client: StatelessLLMClient):
        self.llm = llm_client

    async def generate_plan(self, query: str, strategy_name: str) -> QueryPlan:
        if strategy_name not in ROUTING_STRATEGIES:
            raise ValueError(f"未知の分割方針です: {strategy_name}")

        system_prompt = ROUTING_STRATEGIES[strategy_name]
        return await self.llm.call_structured(
            system_prompt=system_prompt,
            user_prompt=f"入力クエリ: {query}",
            schema=QueryPlan,
        )
