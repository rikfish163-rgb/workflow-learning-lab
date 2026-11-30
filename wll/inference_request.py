"""Standard-library chat request contract for the streaming service and vLLM gateway."""

import math

MAX_CONTEXT = 16384
MAX_OUTPUT = 1024


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _validate_json_request(body, model_id):
    # Match the source-pinned JSON service in scripts/serve_qwen38.py.
    if not set(body) <= {"model", "messages", "max_tokens", "temperature", "seed"}:
        raise RequestError("unsupported_request_fields")
    if body.get("model") != model_id:
        raise RequestError("wrong_model")
    messages = body.get("messages")
    if (
        not isinstance(messages, list) or not 1 <= len(messages) <= 256
        or any(not isinstance(message, dict) or set(message) != {"role", "content"}
               or message["role"] not in ("system", "user", "assistant")
               or not isinstance(message["content"], str) for message in messages)
    ):
        raise RequestError("invalid_messages")
    max_new = body.get("max_tokens", 512)
    temperature = body.get("temperature", 0.7)
    seed = body.get("seed", 0)
    if (
        type(max_new) is not int or not 1 <= max_new <= MAX_OUTPUT
        or type(temperature) not in (int, float) or not math.isfinite(temperature)
        or not 0 <= temperature <= 2 or type(seed) is not int or not 0 <= seed < 2**31
    ):
        raise RequestError("invalid_generation_parameters")
    return {"messages": messages, "max_new": max_new, "temperature": float(temperature), "seed": seed}


def validate_request(body, model_id):
    if not isinstance(body, dict):
        raise RequestError("unsupported_request_fields")
    if type(body.get("stream", False)) is not bool:
        raise RequestError("invalid_stream")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise RequestError("single_sequence_required")
    options = body.get("stream_options", {})
    if (not isinstance(options, dict) or not set(options) <= {"include_usage"}
            or type(options.get("include_usage", False)) is not bool
            or ("stream_options" in body and not body.get("stream", False))):
        raise RequestError("invalid_stream_options")
    request = _validate_json_request({
        key: value for key, value in body.items() if key not in {"stream", "stream_options", "n"}
    }, model_id)
    return {**request, "stream": body.get("stream", False),
            "include_usage": options.get("include_usage", False)}
