"""OpenAI-compatible generation and request sharing within a sample."""

from __future__ import annotations

import json
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from mosaicrag.dependencies import require_module
from mosaicrag.generation.parameters import build_model_extra_body


@dataclass(slots=True)
class OpenAIChatBackend:
    model_name: str
    base_url: str
    api_key: str = field(repr=False)
    temperature: float = 0.0
    top_p: float | None = None
    enable_thinking: bool = False
    enable_request_memoization: bool = True
    client: Any = field(init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _requests: dict[str, Future[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.client = require_module("openai").OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
        )

    def close(self) -> None:
        self.client.close()

    def reset_request_memoization(self) -> None:
        with self._lock:
            if any(not request.done() for request in self._requests.values()):
                raise RuntimeError("Cannot start a sample while previous requests are running.")
            self._requests.clear()

    def _request_arguments(
        self, prompt: str, generation_cfg: dict[str, Any], system_prompt: str,
    ) -> dict[str, Any]:
        temperature = generation_cfg.get("temperature")
        top_p = generation_cfg.get("top_p")
        if top_p is None:
            top_p = self.top_p
        arguments = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": int(generation_cfg.get("max_tokens", 128)),
            "temperature": float(self.temperature if temperature is None else temperature),
        }
        if top_p is not None:
            arguments["top_p"] = float(top_p)
        extra_body = build_model_extra_body(
            self.model_name, enable_thinking=self.enable_thinking, base_url=self.base_url,
        )
        if extra_body:
            arguments["extra_body"] = extra_body
        return arguments

    def _send(self, arguments: dict[str, Any], stop_words: list[str]) -> str:
        response = self.client.chat.completions.create(**arguments)
        output = str(response.choices[0].message.content or "").strip()
        for stop_word in stop_words:
            if stop_word in output:
                output = output.split(stop_word, 1)[0].rstrip()
        return output

    def generate(
        self, prompt: str, *, generation_cfg: dict[str, Any], system_prompt: str,
    ) -> str:
        stop_words = list(generation_cfg.get("stop_words", []))
        arguments = self._request_arguments(prompt, generation_cfg, system_prompt)
        if not self.enable_request_memoization:
            return self._send(arguments, stop_words)

        key = json.dumps((arguments, stop_words), ensure_ascii=False, sort_keys=True)
        with self._lock:
            request = self._requests.get(key)
            if request is None:
                request = Future()
                self._requests[key] = request
                send_request = True
            else:
                send_request = False
        if not send_request:
            return request.result()

        try:
            output = self._send(arguments, stop_words)
        except BaseException as exc:
            request.set_exception(exc)
            raise
        request.set_result(output)
        return output


@dataclass(slots=True)
class ConfiguredGenerator:
    backend: OpenAIChatBackend
    generation_cfg: dict[str, Any]
    system_prompt: str

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        return self.backend.generate(
            prompt,
            generation_cfg=self.generation_cfg,
            system_prompt=self.system_prompt if system_prompt is None else system_prompt,
        )


def generate_text(
    generator: ConfiguredGenerator, prompt: str, *, system_prompt: str | None = None,
) -> str:
    if system_prompt is None:
        return generator.generate(prompt)
    return generator.generate(prompt, system_prompt=system_prompt)


def generate_json(
    generator: ConfiguredGenerator,
    prompt: str,
    *,
    stage: str,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    output = generate_text(generator, prompt, system_prompt=system_prompt)
    decoder = json.JSONDecoder()
    for index, character in enumerate(output):
        if character == "{":
            try:
                payload, _ = decoder.raw_decode(output, index)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
    raise ValueError(f"{stage} returned no valid JSON object.")
