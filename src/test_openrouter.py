import asyncio
from llm_client import StatelessLLMClient
from schemas import QueryPlan

async def test_openrouter():
    client = StatelessLLMClient(
        backend="openai",
        model_name="google/gemma-4-26b-a4b-it",
        api_key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        seed=42,
        extra_body={
            "provider": {
                "order": ["deepinfra"],      # プロバイダスラッグは小文字で指定
                "allow_fallbacks": False,    # 別プロバイダへの自動切替を禁止
                "require_parameters": True,  # Structured Outputs対応先のみに限定
            }
        },
    )
    plan = await client.call_structured(
        system_prompt="Split the query into minimal subtasks in English.",
        user_prompt="Who directed the movie that won Best Picture in 2020?",
        schema=QueryPlan,
    )
    print(plan.model_dump_json(indent=2))
    print("Usage:", client.get_usage_summary())

asyncio.run(test_openrouter())
