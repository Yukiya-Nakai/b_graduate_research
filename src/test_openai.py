import asyncio
from llm_client import StatelessLLMClient
from schemas import QueryPlan

TEST_CONFIGS = {
    "qwen38_27b": {
        "backend": "openai",
        "model_name": "qwen/qwen3.8-27b",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "seed": 42,
        "extra_body": {"provider": {"order": ["deepinfra"], "allow_fallbacks": False, "require_parameters": True}},
    },
    "gemma3_4b": {
        "backend": "openai",
        "model_name": "google/gemma-3-4b-it",
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "seed": 42,
        "extra_body": {"provider": {"order": ["deepinfra"], "allow_fallbacks": False, "require_parameters": True}},
    },
    "gpt61_terra": {
        "backend": "openai",
        "model_name": "gpt-6.1-terra",
        "api_key_env": "OPENAI_API_KEY",
        "temperature": None,
        "reasoning_effort": "low",
        "service_tier": "flex",
        "seed": 42,
        "timeout": 180.0,
    },
}

async def test_all():
    for name, cfg in TEST_CONFIGS.items():
        try:
            client = StatelessLLMClient(**cfg)
            plan = await client.call_structured(
                system_prompt="Split the query into minimal subtasks in English.",
                user_prompt="Who directed the movie that won Best Picture in 2020?",
                schema=QueryPlan,
            )
            print(f"[OK] {name}: {len(plan.tasks)} tasks | {client.get_usage_summary()}")
        except Exception as e:
            print(f"[NG] {name}: {e}")

asyncio.run(test_all())
