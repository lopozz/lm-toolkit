# 🤖 lm-toolkit

Handy scripts to run, evaluate, and train Language Models.

## 🛠 Installation & Setup

Clone the repository together with its Git submodules:

```bash
git clone --recurse-submodules https://github.com/lopozz/lm-toolkit.git
cd lm-toolkit
```

If the repository was already cloned without submodules, initialize them with:

```bash
git submodule update --init --recursive
```

### Install the Python Library

Create and activate the virtual environment:

```bash
uv venv
source .venv/bin/activate
```

Install the package:

```bash
uv pip install -e .
```

### Install the Hugging Face CLI

```bash
curl -LsSf https://hf.co/cli/install.sh | bash
```

## 🦙 Build llama.cpp

`llama.cpp` is included in this repository as a Git submodule under:

For complete build instructions, including CUDA, Metal, Vulkan, HIP, SYCL, and other backends, see the official llama.cpp build documentation:

https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md


## 🌐 Run a llama.cpp Server

### Download a GGUF Model

For example, download Gemma 3 1B:

```bash
mkdir -p models/gemma3

hf download \
  unsloth/gemma-3-1b-it-GGUF \
  gemma-3-1b-it-Q2_K.gguf \
  --local-dir models/gemma3
```

### Start the Server

```bash
llama.cpp/build/bin/llama-server \
  -m models/gemma3/gemma-3-1b-it-Q2_K.gguf \
  -c 8192 \
  --host 127.0.0.1 \
  --port 8080
```

For GPU offloading:

```bash
llama.cpp/build/bin/llama-server \
  -m models/gemma3/gemma-3-1b-it-Q2_K.gguf \
  -c 8192 \
  -ngl 99 \
  --host 127.0.0.1 \
  --port 8080
```

Open the chat UI:

```text
http://127.0.0.1:8080
```

### Test the API

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [
      {
        "role": "system",
        "content": "Sei un assistente utile e preciso. Rispondi in italiano."
      },
      {
        "role": "user",
        "content": "Ciao, raccontami brevemente cosa sai fare."
      }
    ],
    "temperature": 0.7,
    "max_tokens": 500
  }'
```

The server exposes an OpenAI-compatible API at:

```text
http://127.0.0.1:8080/v1
```


## 🏋️ Train

Three scripts, one for each kind of model head. Each reads one YAML (any key can be
overridden with `key=value`), takes its data from a name in that YAML and writes the model
to `training.output_dir`.

| Script | Trains | Config | Data |
|---|---|---|---|
| `scripts/train/causal_lm.py` | a causal LM with LoRA (Unsloth) | `configs/train/functiongemma_mobile_actions.yaml`, `functiongemma_xlam.yaml` | `dataset.config`: a benchmark config in `configs/ds/text/` (`mobile-actions.yml`, `xlam.yml`) |
| `scripts/train/sequence_classification.py` | an encoder, full fine-tuning | `configs/train/sequence_classification.yaml` | `dataset.name`: `IronITA`, `HaSpeeDe2`, `SENTIPOLC`, `TextualEntailment` |
| `scripts/train/token_classification.py` | an encoder for UPOS tagging or events, full fine-tuning | `configs/train/token_classification.yaml` | `dataset.name`: `ISDT`, `PoSTWITA`, `EVENTI`, `FACTA` |

```bash
uv run python scripts/train/sequence_classification.py \
  --config-path configs/train/sequence_classification.yaml \
  dataset.name=IronITA model=dbmdz/bert-base-italian-xxl-uncased training.seed=0

uv run python scripts/train/token_classification.py \
  dataset.name=ISDT model=jhu-clsp/mmBERT-base
```

The classification tasks are classes in `lm_toolkit/tasks/sequence_classification/` and
`lm_toolkit/tasks/token_classification/`, with mteb metadata and a pinned dataset revision.
Adding a task means adding a class and registering it. The two classification scripts train on
the `train` split and score the `test` split after every epoch, and they keep the best epoch.
Because `test` also picks the epoch and the learning rate, the scores are a little optimistic:
use them to compare models that were trained the same way.

`EVENTI` (event detection, scored with the strict span F1) and `FACTA` (event factuality,
scored with the accuracy on the event tokens) read private Hub datasets made by
`scripts/data/convert_event_corpora.py` from the EVALITA corpora (the data cannot be
redistributed without permission). Log in with `hf auth login` first. Their training data has
a `source` column; to train on some parts only, add for example `+dataset.train_sources=[fbk]`.

Score a trained classification model on its task (results are cached under `results/`):

```bash
uv run python scripts/evaluate/sequence_classification.py \
  --model <run folder>/checkpoint-<step> --tasks IronITA --device cuda
uv run python scripts/evaluate/token_classification.py \
  --model <run folder>/checkpoint-<step> --device cuda
```

Turn a LoRA checkpoint into GGUF models:

```bash
uv run python scripts/export/gguf.py outputs/trainer_output/<run>/checkpoint-<step>
```

## 🔎 Hyperparameter search

`scripts/train/search_hyperparameters.py` runs a training script once per trial, with Optuna
choosing the settings. It works with any of the three scripts: a trial config only needs a
`training` section, and the run must leave a `trainer_state.json` in `training.output_dir`.

```bash
uv run python scripts/train/search_hyperparameters.py \
  --config-path configs/train/search_sequence_classification.yaml \
  study=ironita-dbmdz fixed.dataset.name=IronITA \
  fixed.model=dbmdz/bert-base-italian-xxl-uncased
```

This one is a 9-trial grid over the learning rate and the seed. A classification trial keeps only its scores (`trainer_state.json`), not the model, so its score is the last epoch's; to keep a model, train with the best settings and `training.save_strategy=epoch`. The table of trials is
`outputs/optuna/<study>/trials.csv`. Run the same command again to resume. The configs for
the causal LM (`search_mobile_actions_*.yaml`, `search_xlam_*.yaml`) work the same way;
`search_token_classification.yaml` is the one for UPOS and events.

## ✂️ Reduce a vocabulary

Following [Load What You Need](https://aclanthology.org/2020.sustainlp-1.16/): keep only the tokens a
language uses, and shrink the embedding matrix with them. Two steps.

```bash
# 1. Count, for each token, the share of lines of a corpus that contain it.
uv run python scripts/data/select_language_vocabulary.py \
  --model jhu-clsp/mmBERT-base --config-path configs/ds/text/wikipedia-ita.yml

# 2. Keep the tokens that pass the threshold; several count files are merged (the maximum
#    frequency of each token counts). --keep-head keeps the masked-LM head.
uv run python scripts/export/load_what_you_need.py \
  --model jhu-clsp/mmBERT-base --token-stats outputs/vocabulary/<counts>.json \
  --keep-head --output models/mmbert-base-ita-reduced
```

The default threshold is 0.005% of the lines (`--min-paragraph-frequency`), with a lower
one for emoji (`--min-emoji-frequency`). The script prints the reduction in tokens and
parameters. Evaluate the result with `scripts/evaluate/evaluate_mteb.py --model <folder>`.

## 💧 Liquid AI Audio Models

The Liquid audio server (`llama-liquid-audio-server`) is built from a llama.cpp
fork that is not part of the default branch used by this repository. The
recommended way to run it is the pinned CUDA container in
[docker/liquid-audio](docker/liquid-audio/README.md), which builds that fork
independently of the `llama.cpp/` submodule and never touches it.

### Run the server with Docker

From the repository root, with the four GGUF files of
`LiquidAI/LFM2.5-Audio-1.5B-GGUF` in `models/LFM2.5-Audio-1.5B-GGUF`
(download commands below):

```bash
docker compose -f docker/liquid-audio/compose.yaml build        # once, slow
docker compose -f docker/liquid-audio/compose.yaml up -d --no-build
docker compose -f docker/liquid-audio/compose.yaml logs -f       # wait for "Server ready"
```

To skip the build, run the published image (it contains the server only; the
models are still mounted from `models/LFM2.5-Audio-1.5B-GGUF`):

```bash
export LIQUID_IMAGE=ghcr.io/lopozz/liquid-audio-server@sha256:ee59ac1dcf16a21079548bfff1fd6c35ec7eedd950285fc9464f0783f46359bd
docker compose -f docker/liquid-audio/compose.yaml pull
docker compose -f docker/liquid-audio/compose.yaml up -d --no-build
```

The OpenAI-compatible endpoint is `http://127.0.0.1:8081/v1`. This server
implements only the chat-completions API: `/health` and `/v1/models` return 404.
Stop it with:

```bash
docker compose -f docker/liquid-audio/compose.yaml down
```

### Talk to it

[scripts/chats/liquid_audio_chat.py](scripts/chats/liquid_audio_chat.py) is an
interactive push-to-talk client. It needs a microphone and speakers on the host;
the container only provides the HTTP endpoint.

```bash
uv run scripts/chats/liquid_audio_chat.py --base-url http://127.0.0.1:8081/v1
```

The default `--base-url` uses port 8080, which matches a server started by hand
(see below), not the container.

Type `/record`, speak, then press Enter to stop: the reply streams back as text
and audio, followed by a line of timings. Use headphones, or the microphone picks
up the model's voice.

| Mode (`/mode <name>`) | What it does |
|---|---|
| `audio-chat` (default) | Spoken questions answered from a fixed hotel context. Typed text is ignored. |
| `interleaved` | Free chat. Accepts typed text and `/record` or `/wav <file>`; context is kept across turns. |
| `asr` | `/record` or `/wav <file>` returns the transcription. |
| `tts` | Type text and it is spoken. |

Other commands: `/reset` clears the conversation, `/help`, `/quit`.
`--max-tokens` limits the reply length. `--no-audio-playback` turns off playback.

For an automated check of the container (TTS, ASR, interleaved input and a
continuation turn), run `python3 docker/liquid-audio/smoke_test.py`.

### Build the server without Docker

The sections below build the same server directly on the host, from the
llama.cpp submodule switched to the fork branch. The models are the same.

Support for:

```text
LiquidAI/LFM2.5-Audio-1.5B-GGUF
```

is currently being developed in the following llama.cpp pull request:

https://github.com/ggml-org/llama.cpp/pull/18641

The implementation required by the Liquid Audio model is not part of the default llama.cpp branch used by this repository. To experiment with the model, switch the llama.cpp submodule to the code from PR `#18641` before building.

### Switch the llama.cpp Submodule to the Liquid Audio Branch

Support for `LiquidAI/LFM2.5-Audio-1.5B-GGUF` is currently being developed in:

https://github.com/ggml-org/llama.cpp/pull/18641

The PR is based on the following branch:

```text
tdakhran:tarek/feat/os-lfm2.5-audio-1.5b-upstream
```

Because this support is not yet available on the default llama.cpp branch, switch the `llama.cpp` submodule to the PR branch before building.

From the repository root:

```bash
cd llama.cpp

git remote add tdakhran https://github.com/tdakhran/llama.cpp.git
git fetch tdakhran

git switch --track \
  tdakhran/tarek/feat/os-lfm2.5-audio-1.5b-upstream
```

Return to the project root:

```bash
cd ..
```

> **Note:** switching branches inside the submodule changes the local llama.cpp checkout. Running `git submodule update --init --recursive` from the parent repository restores the commit recorded by `lm-toolkit`.

### Build the Liquid Audio Targets

The Liquid Audio implementation is still a draft pull request, so not all llama.cpp targets are guaranteed to build.

After switching the `llama.cpp` submodule to the Liquid Audio branch, configure the build:

```bash
cmake \
  -S llama.cpp \
  -B llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release
```

Then build only the targets required for Liquid Audio, as suggested in the PR discussion:

https://github.com/ggml-org/llama.cpp/pull/18641#issuecomment-4016884412

```bash
cmake \
  --build llama.cpp/build \
  --target llama-server \
  --target llama-liquid-audio-server \
  --target llama-liquid-audio-cli \
  -j
```

The resulting binaries are available under:

```text
llama.cpp/build/bin/
```

In particular:

```text
llama-server
llama-liquid-audio-server
llama-liquid-audio-cli
```

#### LFM2.5-Audio-1.5B-GGUF usage instructions

Download the Q4 model components:

```bash
mkdir -p models/LFM2.5-Audio-1.5B-GGUF

hf download \
  LiquidAI/LFM2.5-Audio-1.5B-GGUF \
  LFM2.5-Audio-1.5B-Q4_0.gguf \
  mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf \
  vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf \
  tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf \
  --local-dir models/LFM2.5-Audio-1.5B-GGUF
```

Set the model directory:

```bash
export CKPT="$PWD/models/LFM2.5-Audio-1.5B-GGUF"
```

The **TTS mode** generates audio from a text prompt.

The system prompt selects the TTS mode and voice, while `-p` contains the text to be spoken.

For example:

```bash
llama.cpp/build/bin/llama-liquid-audio-cli \
  -m "$CKPT/LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -mm "$CKPT/mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -mv "$CKPT/vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  --tts-speaker-file "$CKPT/tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -sys "Perform TTS. Use the US male voice." \
  -p "Can you tell me how to get to the hotel?" \
  --output input.wav
```

This creates:

```text
input.wav
```

The available voice-specific TTS system prompts include:

```text
Perform TTS. Use the US male voice.
Perform TTS. Use the UK male voice.
Perform TTS. Use the US female voice.
Perform TTS. Use the UK female voice.
```

The **interleaved mode** accepts audio input and can also be conditioned with additional text through `-p`.

For example, the following command listens to `input.wav` while providing additional textual information about the hotel location:

```bash
llama.cpp/build/bin/llama-liquid-audio-cli \
  -m "$CKPT/LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -mm "$CKPT/mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -mv "$CKPT/vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  --tts-speaker-file "$CKPT/tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf" \
  -sys "Respond with interleaved text and audio." \
  -p "Answer that the hotel is located at Piazza dei Fiori 3." \
  --audio input.wav \
  --output response.wav
```



### Return to the Repository-Pinned llama.cpp Version

To return to the llama.cpp revision tracked by `lm-toolkit`:

```bash
git submodule update --init --recursive --force
```

You can inspect the currently checked-out submodule revision with:

```bash
git submodule status
```
