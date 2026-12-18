"""Check input/output transcripts with OpenAI's ``gpt-live-1``.

Streams ONE audio clip to the Live API (``wss://api.openai.com/v1/live/sessions``)
and verifies that a single exchange returns:

1. the user's speech as text   (``session.input_transcript.delta``),
2. the model's reply as text   (``session.output_transcript.delta``),
3. the model's reply as audio  (``session.output_audio.delta``, saved to a WAV).

gpt-live-1 is full-duplex and uses its own protocol (not ``v1/realtime``), so
the ``openai`` SDK is not used here; the script talks to the WebSocket directly.
The clip is streamed at real-time speed, followed by silence so the server
detects the end of the turn on its own. There is no "output done" event on the
WebSocket, so the script stops after the reply has been quiet for a few seconds.

Usage:

```
export OPENAI_API_KEY=...

# Generate the input clip with OpenAI TTS (default phrase)
uv run python scripts/chats/live_voice_chat.py

# Use your own clip (any WAV; converted to 24 kHz mono PCM16)
uv run python scripts/chats/live_voice_chat.py --wav my_question.wav

# Italian
uv run python scripts/chats/live_voice_chat.py --language Italian \
    --say "Ciao! Il mio numero d'ordine è A 7, 4, 9, K. Puoi ripeterlo?"

# With a backend model for reasoning/tools (delegation), if the API requires it
uv run python scripts/chats/live_voice_chat.py --backend-model <model-name>
```

Unverified assumptions (check the first run's output if something fails):
- ``delegation`` may or may not be required in ``session.start``; it is only
  sent when ``--backend-model`` is given.
- Turn detection settings are undocumented in the pages I read, so the server
  default is used.
"""

import os
import sys
import json
import time
import base64
import asyncio
import argparse

import numpy as np
import soundfile as sf

from pathlib import Path
from openai import AsyncOpenAI
from websockets.asyncio.client import connect

URL = "wss://api.openai.com/v1/live/sessions"
SAMPLE_RATE = 24_000  # mono, signed 16-bit little-endian PCM
DEFAULT_SAY = "Hello! My order number is A 7, 4, 9, K. Can you repeat it back to me?"
CHUNK_SECONDS = 0.1
TRAILING_SILENCE_SECONDS = 3.0
SILENCE_THRESHOLD = 200  # int16 peak below this is treated as silence
# High-frequency events that are only logged on first occurrence.
KNOWN_EVENTS = {
    "session.input_transcript.delta",
    "session.output_transcript.delta",
    "session.output_audio.delta",
    "session.usage.updated",
}


def load_wav_as_pcm16(path: str) -> bytes:
    """Load any WAV file and return 24 kHz mono PCM16 little-endian bytes."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        n_out = int(round(len(mono) * SAMPLE_RATE / sr))
        mono = np.interp(
            np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono
        )
    return (np.clip(mono, -1.0, 1.0) * 32767).astype("<i2").tobytes()


async def synthesize_clip(text: str, voice: str) -> bytes:
    """Generate the input clip with OpenAI TTS (raw 24 kHz PCM16)."""
    resp = await AsyncOpenAI().audio.speech.create(
        model="gpt-4o-mini-tts", voice=voice, input=text, response_format="pcm"
    )
    return resp.content


def save_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.frombuffer(pcm, dtype="<i2"), SAMPLE_RATE, subtype="PCM_16")


async def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)

    # --- Input clip -------------------------------------------------------
    if args.wav:
        input_pcm = load_wav_as_pcm16(args.wav)
        print(f"[input] {args.wav}")
    else:
        print(f"[input] generating clip with TTS: {args.say!r}")
        input_pcm = await synthesize_clip(args.say, args.tts_voice)
        save_wav(out_dir / "live_input.wav", input_pcm)
    print(f"[input] {len(input_pcm) / 2 / SAMPLE_RATE:.2f}s of audio")

    instructions = args.instructions
    if args.language:
        instructions += f" Always speak and reply in {args.language}."

    session = {
        "model": args.model,
        "instructions": instructions,
        "audio": {
            "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
            "output": {"voice": args.voice},
        },
    }
    if args.backend_model:
        session["delegation"] = {
            "type": "responses",
            "responses": {"model": args.backend_model},
        }

    user_transcript = ""
    model_transcript = ""
    audio_chunks: list[bytes] = []
    usage = None
    event_counts: dict[str, int] = {}
    t_start = t_first_user_text = t_first_text = t_first_audio = None
    last_output_activity = None
    sending_done = asyncio.Event()

    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    async with connect(URL, additional_headers=headers, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.start", "session": session}))

        # Wait for the session to be ready before sending audio.
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "session.started":
                print(f"[session] started: {json.dumps(event)[:300]}")
                break
            if event["type"] == "error":
                print(f"[error] {event}")
                return 1
            print(f"[session] (before start) {event['type']}")

        async def sender() -> None:
            nonlocal t_start
            t_start = time.perf_counter()
            step = int(SAMPLE_RATE * CHUNK_SECONDS) * 2
            silence = b"\x00" * int(SAMPLE_RATE * TRAILING_SILENCE_SECONDS) * 2
            payload = input_pcm + silence
            for i in range(0, len(payload), step):
                chunk = payload[i : i + step]
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.input_audio.append",
                            "audio": base64.b64encode(chunk).decode(),
                        }
                    )
                )
                await asyncio.sleep(CHUNK_SECONDS)  # stream at real-time speed
            sending_done.set()

        send_task = asyncio.create_task(sender())

        # --- Receive until the reply goes quiet after we finished sending --
        try:
            while True:
                # Checked on every iteration, not only on recv timeouts: the
                # server streams (silent) audio continuously, so recv() rarely
                # times out.
                if sending_done.is_set():
                    t_now = time.perf_counter()
                    waited = t_now - t_start
                    quiet = (
                        last_output_activity is not None
                        and t_now - last_output_activity > args.quiet_seconds
                    )
                    no_reply = (
                        last_output_activity is None and waited > args.no_reply_seconds
                    )
                    if quiet or no_reply or waited > args.max_seconds:
                        if last_output_activity is None:
                            print("[warn ] no model output received; giving up")
                        break

                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

                event = json.loads(raw)
                et = event["type"]
                event_counts[et] = event_counts.get(et, 0) + 1
                now = time.perf_counter()

                # Live log: first occurrence of each event type (audio bytes
                # truncated), so you can see what the server is doing.
                if et not in KNOWN_EVENTS or (
                    event_counts[et] == 1 and not et.endswith("_transcript.delta")
                ):
                    preview = {
                        k: (v[:40] + "..." if isinstance(v, str) and len(v) > 40 else v)
                        for k, v in event.items()
                    }
                    print(f"[{now - t_start:6.2f}s] {et}: {json.dumps(preview)[:300]}")

                if et == "error":
                    print(f"[error] {event}")
                    break
                elif et == "session.input_transcript.delta":
                    t_first_user_text = t_first_user_text or now
                    user_transcript += event["delta"]
                    print(f"[{now - t_start:6.2f}s] user  : {event['delta']!r}")
                elif et == "session.output_transcript.delta":
                    t_first_text = t_first_text or now
                    last_output_activity = now
                    model_transcript += event["delta"]
                    print(f"[{now - t_start:6.2f}s] model : {event['delta']!r}")
                elif et == "session.output_audio.delta":
                    chunk = base64.b64decode(event["delta"])
                    audio_chunks.append(chunk)
                    # The model is full-duplex and streams audio continuously,
                    # including silence: only count audible chunks as activity.
                    samples = np.frombuffer(chunk, dtype="<i2")
                    if samples.size and np.abs(samples).max() > SILENCE_THRESHOLD:
                        t_first_audio = t_first_audio or now
                        last_output_activity = now
                elif et in ("session.usage.updated", "session.closed"):
                    usage = event.get("usage", event)
        finally:
            send_task.cancel()
            try:
                await ws.send(json.dumps({"type": "session.close"}))
                # Give the server a moment to send the final usage.
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    event = json.loads(raw)
                    if event["type"] == "session.closed":
                        usage = event.get("usage", event)
                        break
            except Exception:
                pass

    # --- Report -----------------------------------------------------------
    reply_pcm = b"".join(audio_chunks)
    reply_path = out_dir / "live_reply.wav"
    if reply_pcm:
        save_wav(reply_path, reply_pcm)

    def ms(t):
        return f"{(t - t_start) * 1000:.0f} ms" if t is not None else "n/a"

    print("\n=== Result ===")
    print(f"user transcript      : {user_transcript.strip() or '(none)'}")
    print(f"model transcript     : {model_transcript.strip() or '(none)'}")
    print(
        f"reply audio          : "
        f"{len(reply_pcm) / 2 / SAMPLE_RATE:.2f}s -> {reply_path if reply_pcm else '(none)'}"
    )
    print(f"first user text      : {ms(t_first_user_text)}  (from start of streaming)")
    print(f"first model text     : {ms(t_first_text)}  (from start of streaming)")
    print(f"first model audio    : {ms(t_first_audio)}  (from start of streaming)")
    print(f"events received      : {event_counts}")
    if usage is not None:
        print(f"usage                : {json.dumps(usage)}")

    checks = {
        "user speech as text": bool(user_transcript.strip()),
        "model reply as text": bool(model_transcript.strip()),
        "model reply as audio": bool(reply_pcm),
    }
    print("\n=== Checks ===")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wav", help="Input WAV file (default: generate with TTS)")
    p.add_argument("--say", default=DEFAULT_SAY, help="Phrase for the TTS clip")
    p.add_argument("--model", default="gpt-live-1")
    p.add_argument("--voice", default="marin", help="Live output voice")
    p.add_argument("--tts-voice", default="alloy", help="Voice for the input clip")
    p.add_argument("--instructions", default="You are a concise, friendly assistant.")
    p.add_argument(
        "--language", help="Language name, e.g. 'Italian' (added to instructions)"
    )
    p.add_argument(
        "--backend-model", help="Responses backend model for delegation (optional)"
    )
    p.add_argument(
        "--quiet-seconds",
        type=float,
        default=3.0,
        help="Stop after the reply has been quiet this long",
    )
    p.add_argument("--max-seconds", type=float, default=90.0)
    p.add_argument(
        "--no-reply-seconds",
        type=float,
        default=25.0,
        help="Give up if the model produced no output by this time",
    )
    p.add_argument("--out-dir", default="outputs/realtime")
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
