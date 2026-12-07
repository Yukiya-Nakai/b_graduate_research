import asyncio
import os
from typing import Any, Dict, Literal, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class StatelessLLMClient:
    """
    OpenAI / OpenAI互換API（OpenRouter, DeepInfra等）/ Gemini / Ollama を統一管理する完全ステートレスクライアント。
    """

    def __init__(
        self,
        backend: Literal["ollama", "gemini", "openai"],
        model_name: str,
        temperature: Optional[float] = 0.0,
        reasoning_effort: Optional[Literal["none", "low", "medium", "high", "xhigh", "max"]] = None,
        service_tier: Optional[Literal["auto", "default", "flex"]] = None,
        seed: Optional[int] = 42,
        max_tokens: Optional[int] = 4096,
        timeout: float = 120.0,
        max_retries: int = 4,
        num_ctx: int = 8192,
        num_predict: int = 2048,
        api_key_env: Optional[str] = None,
        base_url: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        self.backend = backend
        self.model_name = model_name
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.service_tier = service_tier
        self.seed = seed
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.extra_body = extra_body

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0

        if backend == "ollama":
            import ollama
            self._ollama_client = ollama.AsyncClient()

        elif backend == "gemini":
            import google.generativeai as genai
            load_dotenv()
            api_key = (
                os.environ.get(api_key_env)
                if api_key_env
                else (os.environ.get("GEMINI_API_KEY_ROOTING") or os.environ.get("GEMINI_API_KEY"))
            )
            if not api_key:
                raise ValueError("Gemini APIキーが .env から取得できませんでした。")
            genai.configure(api_key=api_key)
            self._genai = genai

        elif backend == "openai":
            from openai import AsyncOpenAI
            load_dotenv()
            env_name = api_key_env or "OPENAI_API_KEY"
            api_key = os.environ.get(env_name)
            if not api_key:
                raise ValueError(f".env から {env_name} が取得できませんでした。")
            client_kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout}
            if base_url:
                client_kwargs["base_url"] = base_url
            self._openai_client = AsyncOpenAI(**client_kwargs)
        else:
            raise ValueError(f"未対応のバックエンドです: {backend}")

    def get_usage_summary(self) -> Dict[str, int]:
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }

    async def call_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
    ) -> T:
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                if self.backend == "ollama":
                    ollama_options: Dict[str, Any] = {
                        "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict,
                    }
                    if self.temperature is not None:
                        ollama_options["temperature"] = self.temperature
                    if self.seed is not None:
                        ollama_options["seed"] = self.seed

                    response = await self._ollama_client.chat(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        format=schema.model_json_schema(),
                        options=ollama_options,
                    )
                    self.total_calls += 1
                    self.total_input_tokens += int(response.get("prompt_eval_count", 0) or 0)
                    self.total_output_tokens += int(response.get("eval_count", 0) or 0)
                    return schema.model_validate_json(response["message"]["content"])

                elif self.backend == "gemini":
                    model = self._genai.GenerativeModel(
                        model_name=self.model_name,
                        system_instruction=system_prompt,
                    )
                    gen_config_kwargs: Dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                    }
                    if self.temperature is not None:
                        gen_config_kwargs["temperature"] = self.temperature

                    response = await model.generate_content_async(
                        user_prompt,
                        generation_config=self._genai.GenerationConfig(**gen_config_kwargs),
                    )
                    self.total_calls += 1
                    usage = getattr(response, "usage_metadata", None)
                    if usage:
                        self.total_input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
                        self.total_output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)
                    return schema.model_validate_json(response.text)

                elif self.backend == "openai":
                    parse_fn = (
                        getattr(self._openai_client.chat.completions, "parse", None)
                        or self._openai_client.beta.chat.completions.parse
                    )
                    openai_kwargs: Dict[str, Any] = {
                        "model": self.model_name,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "response_format": schema,
                    }
                    if self.seed is not None:
                        openai_kwargs["seed"] = self.seed
                    if self.reasoning_effort is not None:
                        openai_kwargs["reasoning_effort"] = self.reasoning_effort
                    if self.service_tier is not None:
                        openai_kwargs["service_tier"] = self.service_tier

                    # GPT-6.1 Terra等の推論モデル仕様：reasoning_effort が none 以外のときは temperature を送らない
                    is_reasoning_active = (
                        self.reasoning_effort is not None and self.reasoning_effort != "none"
                    )
                    if self.temperature is not None and not is_reasoning_active:
                        openai_kwargs["temperature"] = self.temperature

                    if self.max_tokens is not None:
                        # 推論モデルでは max_completion_tokens、互換APIでは max_tokens を使用
                        if is_reasoning_active:
                            openai_kwargs["max_completion_tokens"] = self.max_tokens
                        else:
                            openai_kwargs["max_tokens"] = self.max_tokens

                    if self.extra_body:
                        openai_kwargs["extra_body"] = self.extra_body

                    completion = await parse_fn(**openai_kwargs)
                    self.total_calls += 1
                    usage = getattr(completion, "usage", None)
                    if usage:
                        self.total_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                        self.total_output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

                    message = completion.choices[0].message
                    if getattr(message, "refusal", None):
                        raise ValueError(f"モデルが応答を拒否しました: {message.refusal}")
                    if message.parsed is None:
                        raise ValueError("Structured Outputs のパース結果が None でした。")
                    return message.parsed

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_sec = 2 ** (attempt + 1)
                    await asyncio.sleep(wait_sec)

        raise RuntimeError(
            f"LLM呼び出しが {self.max_retries} 回失敗しました ({self.backend}/{self.model_name}): {last_error}"
        )
