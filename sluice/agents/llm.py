import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, TypeVar

import requests
from pydantic import BaseModel, ConfigDict, Field

from sluice.agents.cache import CallCache
from sluice.agents.events import LLMCalled, OnEvent, current_node, emit

ENV_KEY = "DEEPSEEK_API_KEY"
BASE_URL = "https://api.deepseek.com"
TIMEOUT = 300  # seconds; the deep model can think for minutes
# The council's other providers (docs/specs/13). A model name says whose it is: a DeepSeek
# model by its own name, a member reached through OpenRouter by this prefix before
# OpenRouter's name for it, and Claude by its own name.
OPENROUTER = "openrouter:"
OPENROUTER_KEY = "OPENROUTER_API_KEY"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_KEY = "ANTHROPIC_API_KEY"
CLAUDE_MAX_TOKENS = 16000  # thinking included; the chair's answer is a short JSON object
# Lets another Claude model answer when the one asked declines on safety grounds.
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
# Default retries per answer, shared by failed requests and answers that fail the caller's check.
RETRIES = 2
# Seconds before re-sending a failed request; the last one repeats when there are more retries.
RETRY_WAITS = (2.0, 4.0)

T = TypeVar("T")


class LLMError(RuntimeError):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        # Answers received before giving up; they were paid for and belong in the usage record.
        self.answers: list[LLMResponse] = []


class ToolCall(BaseModel):
    """One function call the model asked for; `arguments` is its JSON text, as sent."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: str


class ToolSpec(BaseModel):
    """A function the model may call: its name, what it does, its parameters' JSON Schema."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: str
    parameters: dict


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    # The model's function calls, on an assistant message (task 9.2).
    tool_calls: tuple[ToolCall, ...] = ()
    # Which call a tool message answers.
    tool_call_id: str | None = None
    # The thinking that came with an assistant message, sent back when the API asks for it.
    reasoning_content: str | None = None


class LLMRequest(BaseModel):
    """Everything that decides the answer. Two equal requests share one cache entry."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    temperature: float = 0.0
    # DeepSeek only honours JSON mode when the prompt itself mentions "json".
    json_mode: bool = False
    tools: tuple[ToolSpec, ...] = ()
    # "none" makes the model answer in text although tools are listed: the last turn of a loop.
    tool_choice: Literal["auto", "none"] | None = None
    # How hard Claude thinks (docs/specs/13); only Claude takes it.
    effort: Effort | None = None


class LLMResponse(BaseModel):
    text: str
    reasoning: str | None = None  # the deep model's thinking, returned apart from the answer
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False  # True when no call was made for this answer
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None  # "stop", "tool_calls", "length", ...
    # Set when another model than the one asked gave the answer: Claude's refusal fallback.
    served_model: str | None = None


class Completer(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


def cache_key(request: LLMRequest, repeat: int = 0, attempt: int = 0) -> str:
    """Hash of the request plus which sample of it this is.

    `repeat` separates deliberate re-runs of the same grid cell; `attempt`
    separates retries after an answer was rejected. Without them every re-run
    and every retry would get the first answer back.
    """
    payload = {"request": _keyed(request), "repeat": repeat, "attempt": attempt}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


# Fields added for function calling (task 9.2) and for Claude (docs/specs/13), left out of the
# key while empty, so that every request made before them keeps the key it was cached under.
_REQUEST_EXTRAS = {"tools": (), "tool_choice": None, "effort": None}
_MESSAGE_EXTRAS = {"tool_calls": (), "tool_call_id": None, "reasoning_content": None}


def _keyed(request: LLMRequest) -> dict:
    dumped = request.model_dump(mode="json")
    for field, empty in _REQUEST_EXTRAS.items():
        if getattr(request, field) == empty:
            del dumped[field]
    for message, out in zip(request.messages, dumped["messages"], strict=True):
        for field, empty in _MESSAGE_EXTRAS.items():
            if getattr(message, field) == empty:
                del out[field]
    return dumped


def _wire(message: Message) -> dict:
    """A message as the OpenAI-style chat API takes it."""
    out: dict[str, object] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in message.tool_calls
        ]
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    if message.reasoning_content is not None:
        out["reasoning_content"] = message.reasoning_content
    return out


class DeepSeekClient:
    """One chat completion per call, no retries. The key travels in a header.

    OpenRouter speaks the same API: `openrouter_client` is this client pointed
    there, taking the prefix off the model name before sending it.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = BASE_URL,
        post: Callable[..., requests.Response] = requests.post,
        model_prefix: str = "",
    ) -> None:
        self._api_key = api_key
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._post = post
        self._prefix = model_prefix

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.effort is not None:  # it is in the cache key: ignoring it would mislabel
            raise LLMError(f"{request.model} takes no effort setting", retryable=False)
        body: dict[str, object] = {
            "model": request.model.removeprefix(self._prefix),
            "messages": [_wire(m) for m in request.messages],
            "temperature": request.temperature,
            "stream": False,
        }
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}
        if request.tools:
            body["tools"] = [
                {"type": "function", "function": spec.model_dump()} for spec in request.tools
            ]
        if request.tool_choice is not None:
            body["tool_choice"] = request.tool_choice
        try:
            response = self._post(
                self._url,
                json=body,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}".rstrip(": "), retryable=True) from exc
        status = response.status_code
        if status != 200:
            # Rate limits and server faults pass; a bad key, model or request does not.
            raise LLMError(
                f"HTTP {status}: {response.text[:200]}", retryable=status == 429 or status >= 500
            )
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            usage = data.get("usage") or {}
            calls = tuple(
                ToolCall(
                    id=c["id"], name=c["function"]["name"], arguments=c["function"]["arguments"]
                )
                for c in message.get("tool_calls") or []
            )
            return LLMResponse(
                text=message.get("content") or "",
                # DeepSeek's name for the thinking, then OpenRouter's
                reasoning=message.get("reasoning_content") or message.get("reasoning") or None,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                tool_calls=calls,
                finish_reason=choice.get("finish_reason"),
            )
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(f"unexpected answer: {response.text[:200]}", retryable=True) from exc


def openrouter_client(
    api_key: str, post: Callable[..., requests.Response] = requests.post
) -> DeepSeekClient:
    """The council's Gemini and Qwen members, through OpenRouter (docs/specs/13)."""
    return DeepSeekClient(api_key, OPENROUTER_URL, post=post, model_prefix=OPENROUTER)


# A Markdown code fence around the whole answer, as Claude writes JSON without a JSON mode.
_FENCED = re.compile(r"\A\s*```(?:json)?[ \t]*\n(.*?)\n?[ \t]*```\s*\Z", re.DOTALL)


def unfenced(text: str) -> str:
    """What a code fence wrapping the whole of `text` holds; any other text as it is."""
    match = _FENCED.match(text)
    return match.group(1) if match else text


class AnthropicClient:
    """Claude through Anthropic's SDK, one message per call (docs/specs/13).

    Claude may only be the council's chair, which answers in one turn, so tools
    are refused. The SDK's own retries are off: `CachedLLM.complete_checked`
    retries. Opus 5.5 takes no temperature and always thinks; `effort` sets how
    much. With the refusal fallback another Claude model answers when the one
    asked declines on safety grounds; `served_model` then says which one did.
    """

    def __init__(self, api_key: str, create: Callable[..., Any] | None = None) -> None:
        if create is None:
            import anthropic  # only a council run needs it

            sdk = anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=TIMEOUT)
            create = sdk.beta.messages.create
        self._create = create

    def complete(self, request: LLMRequest) -> LLMResponse:
        import anthropic

        if request.tools or request.tool_choice is not None:
            raise LLMError(f"{request.model} is only asked without tools", retryable=False)
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": CLAUDE_MAX_TOKENS,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in request.messages
                if m.role != "system"
            ],
            "betas": [CLAUDE_FALLBACK_BETA],
            "fallbacks": "default",
        }
        if system:
            params["system"] = system
        if request.effort is not None:
            params["output_config"] = {"effort": request.effort}
        try:
            message = self._create(**params)
        except anthropic.APIConnectionError as exc:  # timeouts too
            raise LLMError(f"{type(exc).__name__}: {exc}", retryable=True) from exc
        except anthropic.APIStatusError as exc:
            status = exc.status_code
            raise LLMError(
                f"HTTP {status}: {str(exc)[:200]}",
                retryable=status in (408, 409, 429) or status >= 500,
            ) from exc
        if message.stop_reason == "refusal":  # the fallback declined too
            category = getattr(message.stop_details, "category", None)
            raise LLMError(f"{request.model} declined to answer ({category})", retryable=False)
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(
            # Claude has no JSON mode: a fenced object is what was asked for, unwrapped.
            text=unfenced(text) if request.json_mode else text,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            finish_reason={"end_turn": "stop", "max_tokens": "length"}.get(
                message.stop_reason, message.stop_reason
            ),
            served_model=message.model if message.model != request.model else None,
        )


def key_for(model: str) -> str:
    """The environment variable holding the key that calls to `model` need."""
    if model.startswith(OPENROUTER):
        return OPENROUTER_KEY
    if model.startswith("claude-"):
        return ANTHROPIC_KEY
    if model.startswith("deepseek-"):
        return ENV_KEY
    raise ValueError(f"no provider for model {model!r}")


class RoutedClient:
    """Sends each request to its model's provider (docs/specs/13), by `key_for`.

    `clients` maps a key's variable name to the client using that key; a model
    whose provider has none fails without retries.
    """

    def __init__(self, clients: Mapping[str, Completer]) -> None:
        self._clients = dict(clients)

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            variable = key_for(request.model)
        except ValueError as exc:
            raise LLMError(str(exc), retryable=False) from exc
        client = self._clients.get(variable)
        if client is None:
            raise LLMError(f"{variable} is not set", retryable=False)
        return client.complete(request)


def routed_client(environ: Mapping[str, str]) -> RoutedClient:
    """A client for every provider whose key `environ` holds."""
    makers: dict[str, Callable[[str], Completer]] = {
        ENV_KEY: DeepSeekClient,
        OPENROUTER_KEY: openrouter_client,
        ANTHROPIC_KEY: AnthropicClient,
    }
    return RoutedClient(
        {var: make(key) for var, make in makers.items() if (key := environ.get(var, "").strip())}
    )


class CachedLLM:
    """The only way roles reach the model: cache first, the client on a miss.

    Without a client it only replays, so re-running downstream code on cached
    answers cannot spend anything.
    """

    def __init__(
        self,
        cache: CallCache,
        client: Completer | None = None,
        sleep: Callable[[float], None] = time.sleep,
        on_event: OnEvent | None = None,  # told of every answer handed out (docs/specs/12)
    ) -> None:
        self._cache = cache
        self._client = client
        self._sleep = sleep
        self._on_event = on_event

    def complete(self, request: LLMRequest, repeat: int = 0, attempt: int = 0) -> LLMResponse:
        """The cached answer, or one call whose answer is then cached. Failures are not stored."""
        key = cache_key(request, repeat, attempt)
        stored = self._cache.get(key)
        if stored is not None:
            response = LLMResponse.model_validate_json(stored).model_copy(update={"cached": True})
        else:
            if self._client is None:
                raise LLMError("not in the cache, and no client to ask")
            response = self._client.complete(request)
            self._cache.put(
                key, request.model_dump_json(), response.model_dump_json(exclude={"cached"})
            )
        emit(
            self._on_event,
            LLMCalled(
                node=current_node(),
                model=request.model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cached=response.cached,
                tools=tuple(call.name for call in response.tool_calls),
            ),
        )
        return response

    def complete_checked(
        self,
        request: LLMRequest,
        check: Callable[[LLMResponse], T],
        repeat: int = 0,
        retries: int = RETRIES,
    ) -> tuple[T, list[LLMResponse]]:
        """Ask until `check` accepts an answer, with at most `retries` retries in total.

        `check` turns an answer into what the caller needs and raises ValueError
        (pydantic's ValidationError is one) to reject it. Returns its result and
        every answer received, rejected ones included, for usage accounting.

        A rejected answer stays cached under its attempt number, so a re-run
        replays the same rejections and the same final answer without new calls.
        """
        answers: list[LLMResponse] = []
        failures = 0
        attempt = 0
        while True:
            try:
                response = self.complete(request, repeat, attempt)
            except LLMError as exc:
                if not exc.retryable or failures >= retries:
                    exc.answers = answers
                    raise
                self._sleep(RETRY_WAITS[min(failures, len(RETRY_WAITS) - 1)])
                failures += 1
                continue
            answers.append(response)
            try:
                return check(response), answers
            except ValueError as exc:
                if failures >= retries:
                    error = LLMError(f"no acceptable answer after {attempt + 1} tries: {exc}")
                    error.answers = answers
                    raise error from exc
                failures += 1
                attempt += 1
