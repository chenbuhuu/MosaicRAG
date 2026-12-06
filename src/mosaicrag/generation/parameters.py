"""Model-specific request parameters for OpenAI-compatible APIs."""

from typing import Any
from urllib.parse import urlsplit


def build_model_extra_body(
    model_name: str, *, enable_thinking: bool, base_url: str = "",
) -> dict[str, Any]:
    model_id = str(model_name).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
    extra_body: dict[str, Any] = {}
    if model_id.startswith("qwen"):
        extra_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    hostname = urlsplit(str(base_url or "").strip()).hostname or ""
    if hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai"):
        extra_body["provider"] = {"sort": "price"}
        if model_id.partition(":")[0] == "deepseek-v4.1-flash":
            extra_body["reasoning"] = {"enabled": bool(enable_thinking)}
    return extra_body
