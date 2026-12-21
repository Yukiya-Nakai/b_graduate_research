from typing import Dict
from llm_client import StatelessLLMClient
from schemas import QueryPlan

LANG_RULE = (
    "Write `plan_rationale`, `sub_query`, and `expected_outcome` concisely in the exact same "
    "language as the input query (English for English queries). Use clean ASCII task IDs "
    "(e.g., task_1, task_2)."
)

PROMPT_MECHANICAL_PARALLEL = f"""You are a syntax-based query router.
Mechanically split the input query into subtasks based solely on its surface-level structural components (named entities, independent clauses/conditions, or individual sub-questions).

Strict Constraints:
1. NEVER perform goal-driven backward reasoning (do NOT infer implicit intermediate metrics or hidden reasoning steps); extract and split only the explicit elements appearing in the text.
2. All subtasks are assumed to be completely independent and executed in parallel.
3. You MUST set `dependencies` to an empty list `[]` for EVERY SubTask.
4. {LANG_RULE}"""

PROMPT_MECHANICAL_SERIAL = f"""You are a sequential query router that strictly follows text order.
Split the input query from beginning to end into sequential chunks (semantic segments) in the order they appear in the sentence.

Strict Constraints:
1. NEVER perform goal-driven backward reasoning; generate subtasks strictly in their order of textual appearance.
2. Structure the plan as a strict serial waterfall where each chunk can only be processed after the previous chunk completes.
3. For the n-th SubTask, `dependencies` MUST contain the `task_id` of the (n-1)-th SubTask (only the 1st task has `dependencies=[]`).
4. {LANG_RULE}"""

PROMPT_GOAL_PARALLEL = f"""You are an advanced goal-oriented query router.
Infer the ultimate goal of the input query and comprehensively identify all information elements (intermediate questions) required to achieve that goal.

Strict Constraints:
1. Decompose the identified intermediate questions into independently searchable topics.
2. Formulate complex conditions as parallel search queries that do not depend on one another.
3. Since all subtasks execute concurrently, you MUST set `dependencies` to an empty list `[]` for EVERY SubTask.
4. {LANG_RULE}"""

PROMPT_GOAL_SERIAL = f"""You are an expert Epistemic Planner that designs information-seeking plans under information asymmetry.
Work backward from the ultimate goal of the input query to construct the shortest, minimal-overhead subtask network (DAG) needed to answer it.

Strict Constraints:
1. Strictly infer logical dependencies where "the search query or computation for information B cannot even be formulated until information A is obtained."
2. Whenever such a dependency exists, accurately specify the prerequisite `task_id`(s) in the downstream SubTask's `dependencies` list.
3. For tasks with no dependency (searchable in parallel), set `dependencies` to `[]`, designing an optimal hybrid DAG combining serial and parallel execution as needed.
4. In `expected_outcome`, clearly specify the exact information requirement that downstream tasks depend on.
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
            raise ValueError(f"Unknown routing strategy: {strategy_name}")

        system_prompt = ROUTING_STRATEGIES[strategy_name]
        return await self.llm.call_structured(
            system_prompt=system_prompt,
            user_prompt=f"Input Query: {query}",
            schema=QueryPlan,
        )
