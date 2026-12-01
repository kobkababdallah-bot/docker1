"""
Application settings and thread-safe singleton offline Hugging Face LLM loader.

Enforces offline loading (local_files_only=True) so the app never hits
huggingface.co at runtime or during container restarts.
"""

import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Force Hugging Face libraries into offline mode for runtime safety
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # noqa: E402

logger = logging.getLogger(__name__)


class Settings:
    BASE_DIR: Path = BASE_DIR
    MODEL_ID: str = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    EMBEDDING_MODEL_ID: str = os.getenv(
        "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
    )
    LLM_MODEL_DIR: Path = BASE_DIR / os.getenv("LLM_MODEL_DIR", "models/llm")
    EMBEDDING_MODEL_DIR: Path = BASE_DIR / os.getenv(
        "EMBEDDING_MODEL_DIR", "models/embeddings"
    )
    FAISS_INDEX_DIR: Path = BASE_DIR / os.getenv(
        "FAISS_INDEX_DIR", "models/faiss_index"
    )
    DATA_DIR: Path = BASE_DIR / os.getenv("DATA_DIR", "data")

    MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "320"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.2"))
    MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "4"))
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))
    SEARCH_MAX_RESULTS: int = int(os.getenv("SEARCH_MAX_RESULTS", "3"))

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "5000"))
    FLASK_DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


settings = Settings()

_llm_load_lock = threading.Lock()
_inference_lock = threading.Lock()
_chat_model: ChatHuggingFace | None = None


def get_chat_model() -> ChatHuggingFace:
    """Loads the local Hugging Face chat model once and returns the singleton."""
    global _chat_model
    if _chat_model is not None:
        return _chat_model

    with _llm_load_lock:
        if _chat_model is not None:
            return _chat_model

        if not (settings.LLM_MODEL_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"Local LLM weights not found at '{settings.LLM_MODEL_DIR}'. "
                "Run 'python scripts/download_models.py' first."
            )

        use_gpu = settings.DEVICE == "cuda"
        logger.info(
            "Loading local LLM from %s on device=%s ...",
            settings.LLM_MODEL_DIR,
            settings.DEVICE,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            str(settings.LLM_MODEL_DIR),
            local_files_only=True,
        )

        model_kwargs = {
            "torch_dtype": torch.float16 if use_gpu else torch.float32,
            "low_cpu_mem_usage": True,
            "local_files_only": True,
        }
        if use_gpu:
            model_kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(
            str(settings.LLM_MODEL_DIR),
            **model_kwargs,
        )
        model.eval()

        gen_pipeline = pipeline(
            task="text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=settings.MAX_NEW_TOKENS,
            do_sample=True,
            temperature=settings.TEMPERATURE,
            top_p=0.9,
            repetition_penalty=1.1,
            return_full_text=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        hf_llm = HuggingFacePipeline(pipeline=gen_pipeline)
        _chat_model = ChatHuggingFace(llm=hf_llm, tokenizer=tokenizer)
        logger.info("Local LLM singleton loaded successfully.")
        return _chat_model


def invoke_llm(
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int | None = None,
) -> str:
    """Thread-safe wrapper around the local chat model to avoid CPU thrashing."""
    chat_model = get_chat_model()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    with _inference_lock:
        if max_new_tokens is not None:
            response = chat_model.invoke(
                messages,
                pipeline_kwargs={"max_new_tokens": max_new_tokens},
            )
        else:
            response = chat_model.invoke(messages)

    return str(response.content).strip()
