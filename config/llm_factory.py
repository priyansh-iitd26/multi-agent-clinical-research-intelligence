from typing import Literal
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from config.settings import settings

TierName = Literal["heavy", "medium", "fast"]

def _build_groq_client(model_name: str, temperature: float = 0.0, tools: list | None = None):
    
    llm = ChatGroq(
        model=model_name,
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_retries=3,
        reasoning_effort="medium"
    )

    return llm.bind_tools(tools) if tools else llm

def get_agent_llm(tier: TierName, temperature: float = 0.0, tools: list | None = None):
    """
    returns a primary ChatGroq runnable for the requested tier, chained with automatic
    fallbacks to the other Groq model buckets and local qwen3:4b
    """

    buckets: dict[TierName, str] = {
        "heavy": settings.groq_heavy_model,
        "medium": settings.groq_medium_model,
        "fast": settings.groq_fast_model,
    }

    primary_model = buckets[tier]
    fallback_models = [model for key, model in buckets.items() if key != tier]

    fallbacks = [
        _build_groq_client(model, temperature=temperature, tools=tools)
        for model in fallback_models
    ]

    local_llm = ChatOllama(
        model=settings.ollama_local_fallback_model,
        temperature=temperature,
        num_ctx=8192,
    )

    fallbacks.append(local_llm.bind_tools(tools) if tools else local_llm)

    primary_llm = _build_groq_client(
        primary_model, temperature=temperature, tools=tools
    )
    
    return primary_llm.with_fallbacks(fallbacks)
