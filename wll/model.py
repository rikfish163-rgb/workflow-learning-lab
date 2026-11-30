"""Bounded client for an explicit loopback inference endpoint."""
import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .protocol import fingerprint


class ContextBudgetExceeded(RuntimeError):
    def __init__(self, *args, context_preparation=None, request_dispatched=None):
        super().__init__(*args)
        self.context_preparation = context_preparation
        self.request_dispatched = request_dispatched


def _failure_usage(result):
    usage = result.get("usage") if type(result) is dict else None
    if type(usage) is not dict:
        return None, False
    counts = {
        key: value if type(value := usage.get(key)) is int and value >= 0 else None
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    complete = all(value is not None for value in counts.values())
    complete = complete and counts["total_tokens"] == counts["prompt_tokens"] + counts["completion_tokens"]
    if "usage_complete" in result:
        complete = complete and result["usage_complete"] is True
    return counts, complete


class LocalModel:
    def __init__(self, endpoint, model_id, *, max_tokens=512, temperature=.7, timeout=180,
                 json_output=False, context_tokens=None, token_counter=None, context_policy=None):
        if type(json_output) is not bool:
            raise ValueError("json_output must be a bool")
        if context_policy is not None:
            from .prompt_context import CONTEXT_POLICY

            if (context_policy != CONTEXT_POLICY or type(context_tokens) is not int
                    or context_tokens < 1 or not callable(token_counter)
                    or type(max_tokens) is not int or not 1 <= max_tokens < context_tokens):
                raise ValueError("context preparation requires its policy, capacity and exact token counter")
        elif context_tokens is not None or token_counter is not None:
            raise ValueError("token counting requires an explicit context policy")
        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("use an SSH tunnel to a loopback http endpoint")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("endpoint cannot contain credentials, queries or fragments")
        self.endpoint = endpoint.rstrip("/")
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.json_output = json_output
        self.context_tokens = context_tokens
        self.token_counter = token_counter
        self.context_policy = context_policy
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def generate(self, messages, seed):
        context = None
        if self.context_policy is not None:
            from .prompt_context import prepare_observations

            raw_tokens = self.token_counter(messages)
            messages, context, prepared_tokens = prepare_observations(
                messages, self.token_counter, self.context_tokens - self.max_tokens,
            )
            if (type(raw_tokens) is not int or raw_tokens < 1
                    or type(prepared_tokens) is not int or prepared_tokens < 1):
                raise ValueError("exact prompt token counts must be positive integers")
            context.update({
                "policy": self.context_policy,
                "raw_prompt_tokens": raw_tokens,
                "prepared_prompt_tokens": prepared_tokens,
                "context_tokens": self.context_tokens,
                "reserved_generation_tokens": self.max_tokens,
                "messages_sha256": fingerprint(messages),
            })
            if prepared_tokens + self.max_tokens > self.context_tokens:
                raise ContextBudgetExceeded(context_preparation=context, request_dispatched=False)
        payload = {"model": self.model_id, "messages": messages, "seed": seed,
                   "max_tokens": self.max_tokens, "temperature": self.temperature}
        if self.json_output:
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(self.endpoint + "/chat/completions",
                                         json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        usage, usage_complete = None, False
        try:
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    raw = response.read(4_000_001)
            except urllib.error.HTTPError as error:
                detail = error.read(4096)
                try:
                    failure = json.loads(detail)
                except ValueError:
                    failure = None
                usage, usage_complete = _failure_usage(failure)
                if error.code == 400 and b"context_budget_exceeded" in detail:
                    raise ContextBudgetExceeded(
                        context_preparation=context, request_dispatched=True,
                    ) from error
                raise
            if len(raw) > 4_000_000:
                raise RuntimeError("oversized model response")
            result = json.loads(raw)
            usage, usage_complete = _failure_usage(result)
            response = {"text": result["choices"][0]["message"]["content"],
                        "prompt_tokens": result["usage"]["prompt_tokens"],
                        "completion_tokens": result["usage"]["completion_tokens"],
                        "format_error": result.get("format_error"),
                        "backend": result.get("backend")}
            if context is not None:
                response["context_preparation"] = context
            return response
        except BaseException as error:
            try:
                error.context_preparation = context
                error.request_dispatched = True
                error.usage = usage
                error.usage_complete = usage_complete
            except AttributeError:
                pass
            raise
