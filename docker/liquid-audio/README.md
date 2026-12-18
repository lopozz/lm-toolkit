# Liquid audio container

Run all commands from the `lm-toolkit` root. This setup fetches the committed
Liquid source independently of the local `llama.cpp/` checkout. It never switches,
resets, or deletes that checkout. Model files are mounted read-only.

## 1. Prerequisites and build

Requires Linux x86-64, Docker with Compose 2.30 or newer, an NVIDIA driver
compatible with CUDA 12.6, and the NVIDIA Container Toolkit configured for Docker.
The default build targets compute capability 8.9 (the current RTX 2000 Ada).
For other GPUs, set `CUDA_ARCHITECTURES` and use a distinct image tag.

```bash
nvidia-smi
docker compose version
sha256sum -c docker/liquid-audio/models.sha256
docker compose -f docker/liquid-audio/compose.yaml build
```

The build pins source commit `ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b`
and both CUDA base image digests. Four compile jobs limit memory usage;
set `BUILD_JOBS=2` if needed. No model files or local edits enter the build context.

## 2. Start and inspect

```bash
docker compose -f docker/liquid-audio/compose.yaml up -d --no-build
docker compose -f docker/liquid-audio/compose.yaml logs -f
```

Wait for `Server ready`. The endpoint is `http://127.0.0.1:8081/v1`.
Ctrl-C exits log viewing without stopping the server. This custom server does
not implement the standard llama-server `/health` endpoint; use the inference
checks below. Set `LIQUID_PORT` to change the host port, or `LIQUID_MODELS_DIR`
to an absolute directory containing the four GGUFs.

## 3. Verify before replacing anything

```bash
python3 docker/liquid-audio/smoke_test.py
uv run scripts/chats/liquid_audio_chat.py --base-url http://127.0.0.1:8081/v1
```

The automated check exercises TTS, ASR of the generated speech, interleaved audio
input/output, and a continuation turn. It requires completed streams, nonempty
text, and non-silent PCM. Reports and listenable WAVs go in
`outputs/liquid-container-test/`. This is a functional check, not an accuracy
benchmark. Listen to the audio and inspect the transcription and follow-up answer.
Use a real recording with `--input-wav /absolute/path/request.wav` too.

Compare against the existing native server on port 8080, using the same model
files and arguments (`-ngl 99` for this Compose configuration):

```bash
python3 docker/liquid-audio/smoke_test.py \
  --base-url http://127.0.0.1:8080/v1 \
  --input-wav outputs/liquid-container-test/tts.wav \
  --output-dir outputs/liquid-native-test
```

Run servers sequentially if GPU memory is limited. Outputs need not be bitwise
identical: generation is sampled and build/backend differences can affect it.
Verify transcription quality, audible output, context handling, GPU use, and
practical response time. Keep the checkout until these checks and publication
are complete. Stop this container with:

```bash
docker compose -f docker/liquid-audio/compose.yaml down
```

## 4. Publish the tested image to your GHCR account

Publication is a separate step. Authenticate locally with a GitHub classic PAT
with `write:packages` (enter it at Docker's password prompt; do not commit it).

```bash
docker login ghcr.io -u lopozz
docker tag lm-toolkit/liquid-audio:ec9d1fdd9-cuda12.6-sm89 \
  ghcr.io/lopozz/liquid-audio-server:ec9d1fdd9-cuda12.6-sm89
docker push ghcr.io/lopozz/liquid-audio-server:ec9d1fdd9-cuda12.6-sm89
```

Published image (source `ec9d1fdd9`, CUDA 12.6, compute capability 8.9):

```text
ghcr.io/lopozz/liquid-audio-server@sha256:ee59ac1dcf16a21079548bfff1fd6c35ec7eedd950285fc9464f0783f46359bd
```

The digest identifies this exact image; the tag can be moved, the digest cannot.
To run it instead of building locally (needs the models, as above):

```bash
export LIQUID_IMAGE=ghcr.io/lopozz/liquid-audio-server@sha256:ee59ac1dcf16a21079548bfff1fd6c35ec7eedd950285fc9464f0783f46359bd
docker compose -f docker/liquid-audio/compose.yaml pull
docker compose -f docker/liquid-audio/compose.yaml up -d --no-build
```

When you publish a new build, replace the digest above with the one `docker push`
prints (or `docker buildx imagetools inspect <image>:<tag>`).

Package visibility is managed on GitHub; private images require authenticated
pulls. Do not delete the published version used by experiments.

## Reproducibility and preservation

The image includes `/opt/liquid-audio/provenance/`: the exact source archive,
source revision, CMake cache, and build/runtime package lists. The source archive
preserves the code even if the original fork disappears, but the normal build
still fetches from that fork. Mirror the commit to your own fork for independent
source availability and supply `--build-arg SOURCE_URL=...` when rebuilding.

Ubuntu packages are installed from live repositories, so this recipe does not
claim bit-for-bit reproducible rebuilds. Preserve the final image by registry
digest; fully repeatable rebuilds additionally require a pinned package snapshot
and toolchain. The GPU driver remains a host dependency. Save its version and
the GPU model with benchmark results. `models.sha256` records the exact local
GGUFs used during setup; it does not download the weights.

Optional offline backup after a successful build:

```bash
mkdir -p outputs/liquid-image-backup
docker image save -o outputs/liquid-image-backup/liquid-audio.tar \
  lm-toolkit/liquid-audio:ec9d1fdd9-cuda12.6-sm89
sha256sum outputs/liquid-image-backup/liquid-audio.tar
```

Store that archive off-machine if it is your backup. Restore with
`docker image load -i /path/to/liquid-audio.tar`.
