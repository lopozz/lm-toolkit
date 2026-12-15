# Tool Calling Evaluation

This directory contains an evaluator for tool calling with OpenAI-compatible chat
completion servers. It runs a model on a tool-calling dataset (a class in
`lm_toolkit/tasks/tool_call`, selected by a config in `configs/ds/`) and scores it
with the dataset's own protocol. For AudioFC (read from the transcripts of its
spoken requests) that is Liquid's `audio_fc` package; Google's Mobile Actions is
scored by comparing the calls with the reference. Both have an optional LLM judge for
what the local checks cannot decide. See the docstring of `evaluate_tool_call.py`
for the details.

The evaluator uses the same client path for vLLM, llama.cpp, and any other
server that implements `/v1/chat/completions`.

## Run the Evaluator

The scorer comes with the `tool-call` dependency group. The model config sets the
model name and the system prompt (`configs/model/`).

```bash
uv run --group tool-call python scripts/tool_calls/evaluate_tool_call.py \
  --base-url http://localhost:8000/v1 \
  --api-key EMPTY \
  --model-config configs/model/functiongemma-270m-it.yml \
  --limit 5 \
  --debug
```

`--limit` runs a few rows per task as a smoke test and does not cache anything.
Drop it for the full run, and add `--judge-model` for the judged score.

## vLLM Server

vLLM needs tool calling enabled at server startup. For Mistral/Ministral-family
models, use the Mistral tool parser:

```bash
vllm serve mistralai/Ministral-3-3B-Instruct-2512 \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser mistral
```

Then run the evaluator with `--base-url http://localhost:8000/v1`. Use `--model`
when the name the server exposes differs from the `model` of the model config.

For non-Mistral models, choose the parser recommended by vLLM for that model
family. For example, vLLM documents `llama3_json` for Llama 3.1-style tool
calling.

Reference: https://docs.vllm.ai/en/stable/features/tool_calling/

## llama.cpp Server

llama.cpp tool calling requires `llama-server` with Jinja chat-template support
enabled. The model also needs a tool-aware chat template or a compatible generic
template.

Example with a local GGUF file:

```bash
./llama.cpp/build/bin/llama-server \
  --model /path/to/model.gguf \
  --alias local-llama \
  --host 127.0.0.1 \
  --port 8080 \
  --jinja \
  --no-webui
```

Then run the evaluator with `--base-url http://localhost:8080/v1 --model local-llama`
(the server's `--alias`).

If the model does not have a tool-use template in its metadata, pass an explicit
template:

```bash
./llama.cpp/build/bin/llama-server \
  --model /path/to/model.gguf \
  --alias local-llama \
  --host 127.0.0.1 \
  --port 8080 \
  --jinja \
  --chat-template chatml \
  --no-webui
```

For better tool-calling reliability, prefer models/templates listed by llama.cpp
as native tool-call formats, such as Llama 3.x, Hermes, Qwen 2.5, Mistral Nemo,
Functionary, FireFunction, or Command R.

Reference: https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md

## Common Checks

Check that the server exposes models:

```bash
curl http://localhost:8000/v1/models
curl http://localhost:8080/v1/models
```

If every scenario fails with no tool call, check the server launch flags first.
Sending `tools=[...]` and `tool_choice="auto"` from the client is not enough if
the server was not started with tool-calling support.

If calls are detected but fail, rerun with `--debug --limit 1` to print the
first row's predicted calls and the reason of each score.
