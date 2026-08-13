from __future__ import annotations

import json
import os
import random
import re
import time
from typing import List, Optional, Any, Iterator
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tenacity import retry, stop_after_attempt, wait_random_exponential

load_dotenv()

GROQ_API_KEYS = [
    os.getenv("GROQ_API_KEY_1", os.getenv("GROQ_API_KEY", "")),
    os.getenv("GROQ_API_KEY_2", ""),
    os.getenv("GROQ_API_KEY_3", ""),
    os.getenv("GROQ_API_KEY_4", ""),
]
GROQ_API_KEYS = [k.strip() for k in GROQ_API_KEYS if k and k.strip()]
_key_index = 0

def get_rotated_llm(model_name: str = "llama-3.1-8b-instant", temperature: float = 0.2) -> ChatGroq:
    """Returns a ChatGroq instance with round-robin key rotation to maximize TPM/RPM quotas."""
    global _key_index
    if not GROQ_API_KEYS:
        api_key = os.getenv("GROQ_API_KEY", "")
    else:
        api_key = GROQ_API_KEYS[_key_index % len(GROQ_API_KEYS)]
        _key_index += 1

    return ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        max_retries=3,
    )

LLM_CONFIGS = {
    "router": ("llama-3.1-8b-instant", 0),
    "research": ("llama-3.1-8b-instant", 0),
    "planner": ("llama-3.1-8b-instant", 0.2),
    "writer": ("llama-3.1-8b-instant", 0.4),
    "image_planner": ("llama-3.1-8b-instant", 0),
    "editor": ("llama-3.1-8b-instant", 0.3),
}

FALLBACK_MODELS = ["llama-3.1-8b-instant"]

@retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(3))
def safe_invoke(llm, messages):
    return llm.invoke(messages)

def recover_failed_generation(err_str: str, schema):
    """Extracts and parses raw JSON string from Groq's failed_generation error payload."""
    start_pos = err_str.find("failed_generation")
    if start_pos == -1:
        return None

    sub = err_str[start_pos:]
    first_brace = sub.find("{")
    if first_brace == -1:
        return None

    # Balance braces to find matching end brace of JSON object
    brace_count = 0
    end_brace = -1
    for idx in range(first_brace, len(sub)):
        char = sub[idx]
        if char == "{":
            brace_count += 1
        elif char == "}":
            brace_count -= 1
            if brace_count == 0:
                end_brace = idx
                break

    if end_brace == -1:
        end_brace = sub.rfind("}")

    raw_json = sub[first_brace:end_brace+1]
    
    # Replace Python boolean/None syntax with standard JSON syntax
    raw_json = re.sub(r':\s*False\b', ': false', raw_json)
    raw_json = re.sub(r':\s*True\b', ': true', raw_json)
    raw_json = re.sub(r':\s*None\b', ': null', raw_json)

    return schema.model_validate_json(raw_json)

def safe_structured_invoke(model_key: str, schema, messages):
    """Get a fresh LLM with rotated key, bind structured output, and recover from tool call failures gracefully."""
    primary_model, temp = LLM_CONFIGS.get(model_key, ("llama-3.1-8b-instant", 0))

    last_err = None
    for attempt in range(len(GROQ_API_KEYS) * 2 or 4):
        try:
            llm = get_rotated_llm(primary_model, temp)
            return llm.with_structured_output(schema).invoke(messages)
        except Exception as e:
            last_err = e
            err_repr = repr(e) + " " + str(getattr(e, "body", "")) + " " + str(e)

            # Recover payload from failed_generation block inside Groq error response
            err_str = str(e)
            if hasattr(e, "body") and isinstance(e.body, dict):
                err_str += " " + str(e.body)
            err_str += " " + repr(e)

            if "failed_generation" in err_str:
                try:
                    obj = recover_failed_generation(err_str, schema)
                    if obj:
                        print(f"[Groq Recovery] Recovered structured output for '{model_key}' from failed_generation payload!")
                        return obj
                except Exception as rec_err:
                    print(f"[Groq Recovery Warning] Failed to parse payload: {rec_err}")

            time.sleep(0.5)

    if last_err:
        raise last_err

def stream_invoke(model_key: str, messages) -> Iterator[str]:
    """Stream LLM tokens one by one as string chunks."""
    primary_model, temp = LLM_CONFIGS.get(model_key, ("llama-3.1-8b-instant", 0.3))
    try:
        llm = get_rotated_llm(primary_model, temp)
        for chunk in llm.stream(messages):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content
    except Exception:
        # Fallback to 8b-instant model if primary fails
        fallback_llm = get_rotated_llm("llama-3.1-8b-instant", temp)
        for chunk in fallback_llm.stream(messages):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content
