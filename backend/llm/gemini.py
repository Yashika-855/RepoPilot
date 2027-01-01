"""The only file that calls the model. LLM_PROVIDER picks Gemini (default) or Groq."""

import hashlib
import json
import logging
import os

_cache = {}
JSON_ATTEMPTS = 2


class LLMError(Exception):
    pass


def provider():
    return os.getenv("LLM_PROVIDER", "gemini").strip().lower()


def model_name():
    if provider() == "groq":
        return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_llm():
    if provider() == "groq":
        from langchain_groq import ChatGroq

        # low reasoning effort saves tokens; only the gpt-oss models accept "low"
        extra = {"reasoning_effort": "low"} if "gpt-oss" in model_name() else {}
        return ChatGroq(
            model=model_name(), api_key=os.environ["GROQ_API_KEY"],
            temperature=0, max_retries=5, **extra
        )
    # imported only when used: this library needs about 50 MB of memory
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name(), api_key=os.environ["GEMINI_API_KEY"], max_retries=3
    )


def _cached(prompt, schema_name, call):
    key = hashlib.sha256(f"{model_name()}|{schema_name}|{prompt}".encode()).hexdigest()
    if key not in _cache:
        try:
            _cache[key] = call()
        except Exception as error:
            logging.exception("Model call failed")
            raise LLMError("Model request failed. Check your key, limits and network.") from error
    return _cache[key]


def ask_text(prompt):
    return _cached(prompt, "text", lambda: str(get_llm().invoke(prompt).text))


def ask_as_text(prompt, schema):
    """Fallback: ask for JSON in ordinary text and check it here instead of on the server."""
    request = (
        f"{prompt}\n\nReply with one JSON object only, with no other text, "
        f"matching this JSON schema:\n{json.dumps(schema.model_json_schema())}"
    )
    llm = get_llm()
    for attempt in range(1, JSON_ATTEMPTS + 1):
        reply = str(llm.invoke(request).text)
        try:
            return schema.model_validate_json(reply[reply.find("{"):reply.rfind("}") + 1])
        except ValueError:
            logging.warning("Reply was not valid JSON (attempt %d)", attempt)
            if attempt == JSON_ATTEMPTS:
                raise


def ask_structured(prompt, schema):
    def call():
        # On Groq, strict mode makes gpt-oss follow the schema instead of only trying to
        strict = {"strict": True} if provider() == "groq" and "gpt-oss" in model_name() else {}
        llm = get_llm().with_structured_output(schema, method="json_schema", **strict)
        try:
            return llm.invoke(prompt)
        except Exception as error:
            if "json_validate_failed" not in str(error):
                raise
            logging.warning("Model returned invalid JSON; asking again as plain text")
        return ask_as_text(prompt, schema)

    return _cached(prompt, schema.__name__, call)
