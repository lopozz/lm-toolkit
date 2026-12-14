"""Parsers for tool calls that a server returns as raw text in the message content.

A server that doesn't know a model's native tool-call format (e.g. llama-server with
FunctionGemma) leaves `message.tool_calls` empty and puts the model's text in
`message.content`. A parser turns that text into calls. It is selected by name with
`tool_call_parser` in the model config (see `TOOL_CALL_PARSERS`).

Each parser takes the content and returns `(calls, invalid, text)`: the parsed calls
(`{"name", "arguments"}`), the names of calls it found but could not parse (e.g. a
truncated generation), and the content without the calls.
"""

import re
from collections.abc import Callable
from typing import Any

_ESCAPE = "<escape>"
_CALL = re.compile(r"call:([A-Za-z0-9_.\-]+)\{")
_CONTROL_TOKENS = ("<start_function_call>", "<end_function_call>")
_BARE_VALUE = re.compile(r"[^,}\]\s<]+")
_BARE_KEY = re.compile(r"[^:,{}\[\]\s<]+")


def _skip_spaces(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _parse_string(text: str, pos: int) -> tuple[str, int]:
    """A string delimited by `<escape>` tokens, which may contain any character."""
    start = pos + len(_ESCAPE)
    end = text.find(_ESCAPE, start)
    if end < 0:
        raise ValueError("unterminated string")
    return text[start:end], end + len(_ESCAPE)


def _parse_value(text: str, pos: int) -> tuple[Any, int]:
    pos = _skip_spaces(text, pos)
    if text.startswith(_ESCAPE, pos):
        return _parse_string(text, pos)
    if pos >= len(text):
        raise ValueError("unexpected end")
    if text[pos] == "{":
        return _parse_object(text, pos)
    if text[pos] == "[":
        return _parse_array(text, pos)

    match = _BARE_VALUE.match(text, pos)
    if match is None:
        raise ValueError(f"unexpected character at {pos}")
    token = match.group()
    literals = {"true": True, "false": False, "null": None}
    if token in literals:
        return literals[token], match.end()
    for convert in (int, float):
        try:
            return convert(token), match.end()
        except ValueError:
            pass
    return token, match.end()


def _parse_array(text: str, pos: int) -> tuple[list[Any], int]:
    pos += 1
    items: list[Any] = []
    while True:
        pos = _skip_spaces(text, pos)
        if pos >= len(text):
            raise ValueError("unterminated array")
        if text[pos] == "]":
            return items, pos + 1
        item, pos = _parse_value(text, pos)
        items.append(item)
        pos = _skip_spaces(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos += 1


def _parse_object(text: str, pos: int) -> tuple[dict[str, Any], int]:
    pos += 1
    result: dict[str, Any] = {}
    while True:
        pos = _skip_spaces(text, pos)
        if pos >= len(text):
            raise ValueError("unterminated object")
        if text[pos] == "}":
            return result, pos + 1

        if text.startswith(_ESCAPE, pos):
            key, pos = _parse_string(text, pos)
        else:
            match = _BARE_KEY.match(text, pos)
            if match is None:
                raise ValueError(f"expected a key at {pos}")
            key, pos = match.group(), match.end()

        pos = _skip_spaces(text, pos)
        if pos >= len(text) or text[pos] != ":":
            raise ValueError(f"expected ':' after {key!r}")
        result[key], pos = _parse_value(text, pos + 1)

        pos = _skip_spaces(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos += 1


def parse_functiongemma(
    content: str,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """FunctionGemma: `<start_function_call>call:name{key:<escape>text<escape>,n:3}
    <end_function_call>`, possibly several in a row (the start token may be missing
    after the first). Strings are delimited by `<escape>`; keys are bare."""
    calls: list[dict[str, Any]] = []
    invalid: list[str] = []
    kept: list[str] = []
    pos = 0
    cursor = 0

    while match := _CALL.search(content, pos):
        try:
            arguments, end = _parse_object(content, match.end() - 1)
        except ValueError:
            invalid.append(match.group(1))
            pos = match.end()
            continue
        calls.append({"name": match.group(1), "arguments": arguments})
        kept.append(content[cursor : match.start()])
        pos = cursor = end

    kept.append(content[cursor:])
    text = "".join(kept)
    if calls:
        for token in _CONTROL_TOKENS:
            text = text.replace(token, "")
    return calls, invalid, text.strip()


TOOL_CALL_PARSERS: dict[str, Callable] = {"functiongemma": parse_functiongemma}
