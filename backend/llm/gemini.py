"""The only file that calls the model."""

import hashlib
import logging
import os

from langchain_google_genai import ChatGoogleGenerativeAI

_cache = {}


class LLMError(Exception):
    pass


def model_name():
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_llm():
    return ChatGoogleGenerativeAI(
        model=model_name(), api_key=os.environ["GEMINI_API_KEY"], max_retries=3
    )


def _cached(prompt, schema_name, call):
    key = hashlib.sha256(f"{model_name()}|{schema_name}|{prompt}".encode()).hexdigest()
    if key not in _cache:
        try:
            _cache[key] = call()
        except Exception as error:
            logging.exception("Gemini call failed")
            raise LLMError("Gemini request failed. Check your key, limits and network.") from error
    return _cache[key]


def ask_text(prompt):
    return _cached(prompt, "text", lambda: str(get_llm().invoke(prompt).text))


def ask_structured(prompt, schema):
    def call():
        llm = get_llm().with_structured_output(schema, method="json_schema")
        return llm.invoke(prompt)

    return _cached(prompt, schema.__name__, call)
