"""Native Ollama /api/chat for long prompts.

The OpenAI-compatible /v1 route ignores options.num_ctx, so Ollama keeps its
loaded context (often 8192) and drops the start of the prompt. Narration and
story-map calls go through /api/chat when the configured base URL is Ollama.
Other providers stay on the OpenAI-compatible client.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# qwen3 measured 32,007 chars as 28,015 tokens. Estimate a little high.
_CHARS_PER_TOKEN_NUM = 32007
_CHARS_PER_TOKEN_DEN = 28015
_CTX_MARGIN = 2048
_CTX_STEP = 4096
_QWEN3_CTX_CAP = 40960
_DEFAULT_CTX_CAP = 32768
_TRUNCATION_SLACK = 512


def estimate_prompt_tokens(text: str) -> int:
    """Token estimate for a qwen-style tokenizer. Slightly high, so the window is not short."""
    chars = len(text or '')
    if chars <= 0:
        return 1
    return max(1, (chars * _CHARS_PER_TOKEN_DEN) // _CHARS_PER_TOKEN_NUM + 32)


def model_context_cap(model: str) -> int:
    """Hard cap for the loaded model. qwen3 architecture stops at 40960."""
    name = (model or '').lower()
    if 'qwen3' in name:
        return _QWEN3_CTX_CAP
    return _DEFAULT_CTX_CAP


def num_ctx_for(prompt: str, output_cap: int, model: str) -> tuple[int, int, bool]:
    """Return (num_ctx, prompt_tokens, fits).

    num_ctx is prompt tokens + output cap + margin, rounded up to 4096, and
    never above the model cap. fits is false when even the cap is too small.
    """
    tokens = estimate_prompt_tokens(prompt)
    output = output_cap if isinstance(output_cap, int) and output_cap > 0 else 512
    needed = tokens + output + _CTX_MARGIN
    cap = model_context_cap(model)
    rounded = max(_CTX_STEP, ((needed + _CTX_STEP - 1) // _CTX_STEP) * _CTX_STEP)
    if rounded > cap or tokens + output + _CTX_MARGIN > cap:
        return cap, tokens, False
    return rounded, tokens, True


def _origin_and_model() -> tuple[str, str] | None:
    try:
        from backend.core.llm_manager import get_llm_manager
        from backend.core.llm_providers_parts.openai_compat import _ollama_origin
        manager = get_llm_manager()
        settings = getattr(manager, 'settings', None) or {}
        base = str(settings.get('openai_base_url') or settings.get('base_url') or '')
        origin = _ollama_origin(base)
        if not origin:
            preset = str(settings.get('llm_provider_preset') or settings.get('connection_provider') or '').lower()
            if preset != 'ollama':
                return None
            origin = _ollama_origin('http://127.0.0.1:11434/v1')
        model = str(settings.get('model_name') or settings.get('model') or '').strip()
        return origin, model or 'qwen3:8b'
    except Exception:  # noqa: BLE001 - a missing manager is not an Ollama host
        return None


def active_ollama() -> tuple[str, str] | None:
    """(origin, model) when the current provider is Ollama, else None."""
    return _origin_and_model()


def prompt_fits(text: str, output_cap: int) -> bool:
    """False only for an Ollama model whose max context cannot hold this prompt."""
    route = active_ollama()
    if route is None:
        return True
    _ctx, _tokens, fits = num_ctx_for(text, output_cap, route[1])
    return fits


def _post_chat(origin: str, payload: dict[str, Any]) -> dict[str, Any]:
    import httpx
    from backend.core.llm_providers_parts.http_and_guards import current_llm_call_timeout
    timeout = current_llm_call_timeout() or 180.0
    response = httpx.post(f'{origin}/api/chat', json=payload, timeout=timeout, trust_env=False)
    response.raise_for_status()
    body = response.json()
    return body if isinstance(body, dict) else {}


def _content_of(body: dict[str, Any]) -> str:
    message = body.get('message') if isinstance(body.get('message'), dict) else {}
    return str(message.get('content') or body.get('response') or '')


def ollama_chat_if_local(prompt: str, **kwargs) -> str | None:
    """Send one native /api/chat call. None means this host is not Ollama."""
    route = active_ollama()
    if route is None:
        return None
    origin, model = route
    output = kwargs.get('max_tokens')
    output_cap = output if isinstance(output, int) and output > 0 else 512
    num_ctx, tokens, fits = num_ctx_for(prompt, output_cap, model)
    if not fits:
        logger.info('ollama prompt_tokens=%s num_ctx=%s truncated=%s', tokens, num_ctx, True)
        return ''
    payload: dict[str, Any] = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'stream': False,
        'options': {'num_ctx': num_ctx, 'num_predict': output_cap},
    }
    if 'qwen3' in model.lower():
        payload['think'] = False
    body = _post_chat(origin, payload)
    evaluated = body.get('prompt_eval_count')
    truncated = isinstance(evaluated, int) and evaluated + _TRUNCATION_SLACK < tokens
    logger.info(
        'ollama prompt_tokens=%s num_ctx=%s prompt_eval_count=%s truncated=%s',
        tokens, num_ctx, evaluated, truncated,
    )
    cap = model_context_cap(model)
    if truncated and num_ctx < cap:
        payload['options']['num_ctx'] = cap
        body = _post_chat(origin, payload)
        evaluated = body.get('prompt_eval_count')
        truncated = isinstance(evaluated, int) and evaluated + _TRUNCATION_SLACK < tokens
        logger.info(
            'ollama prompt_tokens=%s num_ctx=%s prompt_eval_count=%s truncated=%s',
            tokens, cap, evaluated, truncated,
        )
    if truncated:
        return ''
    return _content_of(body)
