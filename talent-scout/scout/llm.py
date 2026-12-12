import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
# Local by default. Needs a tool-calling model, e.g. `ollama pull qwen2.5:7b` or `llama3.1:8b`.
MODEL = os.getenv("LLM_MODEL", "ollama:qwen2.5:7b")
FALLBACK = os.getenv("FALLBACK_MODEL", "")          # optional second local model, e.g. ollama:llama3.1:8b
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", 8192))     # Ollama's default context is small; batches need more


def get_model(name: str | None = None):
    name = name or MODEL
    if name.startswith("ollama:"):
        return init_chat_model(name, temperature=0, num_ctx=NUM_CTX,
                               base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    return init_chat_model(name)


def ask(schema, system: str, user: str):
    """Structured-output call (JSON-schema constrained) with retries, then an optional fallback model."""
    chain = get_model().with_structured_output(schema).with_retry(stop_after_attempt=3)
    if FALLBACK:
        chain = chain.with_fallbacks([get_model(FALLBACK).with_structured_output(schema)])
    return chain.invoke([SystemMessage(system), HumanMessage(user)])
