"""Feasibility check for voice chat with OpenAI's ``gpt-realtime-2.1``.

Sends ONE audio clip to the Realtime API over WebSocket and verifies that a
single exchange returns everything a voice-chat UI needs:

1. the user's speech as text (input audio transcription),
2. the model's reply as text (output audio transcript),
3. the model's reply as audio (saved to a WAV file),

plus latency figures and token usage from ``response.done``.

Usage:

```
export OPENAI_API_KEY=...

# Generate the input clip with OpenAI TTS (default phrase, a few cents at most)
uv run python scripts/chats/realtime_voice_chat.py

# Use your own clip (any WAV; converted to 24 kHz mono PCM16)
uv run python scripts/chats/realtime_voice_chat.py --wav my_question.wav

# Choose the spoken phrase for the generated clip
uv run python scripts/chats/realtime_voice_chat.py --say "My order number is A7 4 9 K."

# Italian conversation (transcription language + reply language)
uv run python scripts/chats/realtime_voice_chat.py --language it \
    --say "Ciao! Il mio numero d'ordine è A 7, 4, 9, K. Puoi ripeterlo?"
```

Notes:
- Server-side turn detection is disabled; the clip is committed manually and
  ``response.create`` is sent explicitly.
- Input transcription runs through a separate transcription model, so it is
  guidance about the input rather than exactly what the model heard.
"""

import os
import sys
import time
import base64
import asyncio
import argparse

import numpy as np
import soundfile as sf

from pathlib import Path
from openai import AsyncOpenAI

SAMPLE_RATE = 24_000  # Realtime API PCM format: 24 kHz, mono, 16-bit LE
DEFAULT_SAY = "Hello! My order number is A 7, 4, 9, K. Can you repeat it back to me?"
CHUNK_BYTES = 32_000  # ~0.67 s of audio per append event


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


async def synthesize_clip(client: AsyncOpenAI, text: str, voice: str) -> bytes:
    """Generate the input clip with OpenAI TTS (raw 24 kHz PCM16)."""
    resp = await client.audio.speech.create(
        model="gpt-4o-mini-tts", voice=voice, input=text, response_format="pcm"
    )
    return resp.content


def save_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.frombuffer(pcm, dtype="<i2")
    sf.write(str(path), samples, SAMPLE_RATE, subtype="PCM_16")


async def run(args: argparse.Namespace) -> int:
    client = AsyncOpenAI()
    out_dir = Path(args.out_dir)

    # --- Input clip -------------------------------------------------------
    if args.wav:
        input_pcm = load_wav_as_pcm16(args.wav)
        print(f"[input] {args.wav}")
    else:
        print(f"[input] generating clip with TTS: {args.say!r}")
        input_pcm = await synthesize_clip(client, args.say, args.tts_voice)
        save_wav(out_dir / "input.wav", input_pcm)
    print(f"[input] {len(input_pcm) / 2 / SAMPLE_RATE:.2f}s of audio")

    user_transcript = ""
    model_transcript = ""
    audio_chunks: list[bytes] = []
    usage = None
    status = None
    t_create = t_first_audio = t_first_text = t_done = None

    instructions = args.instructions
    transcription = {"model": args.transcription_model}
    if args.language:
        # Reply language is controlled through the prompt; the ISO code only
        # guides the (separate) input transcription model.
        instructions += (
            f" Always reply in the language with ISO-639-1 code '{args.language}'."
        )
        transcription["language"] = args.language

    async with client.realtime.connect(model=args.model) as conn:
        await conn.session.update(
            session={
                "type": "realtime",
                "model": args.model,
                "output_modalities": ["audio"],
                "instructions": instructions,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "transcription": transcription,
                        "turn_detection": None,
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "voice": args.voice,
                    },
                },
            }
        )

        # --- Send the clip, commit, request a response --------------------
        for i in range(0, len(input_pcm), CHUNK_BYTES):
            chunk = input_pcm[i : i + CHUNK_BYTES]
            await conn.input_audio_buffer.append(audio=base64.b64encode(chunk).decode())
        await conn.input_audio_buffer.commit()
        t_create = time.perf_counter()
        await conn.response.create()

        # --- Consume events until the response is complete ----------------
        async for event in conn:
            now = time.perf_counter()
            et = event.type

            if et == "error":
                print(f"[error] {event.error}")
                return 1
            elif et == "conversation.item.input_audio_transcription.completed":
                user_transcript = event.transcript
                print(f"[user ] {user_transcript}")
            elif et == "response.output_audio_transcript.delta":
                if t_first_text is None:
                    t_first_text = now
                model_transcript += event.delta
            elif et == "response.output_audio.delta":
                if t_first_audio is None:
                    t_first_audio = now
                audio_chunks.append(base64.b64decode(event.delta))
            elif et == "response.done":
                t_done = now
                status = event.response.status
                usage = event.response.usage
                # The user transcript is asynchronous and may arrive after
                # response.done; wait briefly for it if still missing.
                if user_transcript or not args.wait_for_user_transcript:
                    break
            elif et == "conversation.item.input_audio_transcription.failed":
                print(f"[warn ] input transcription failed: {event.error}")
                break

            if user_transcript and t_done is not None:
                break

    # --- Report -----------------------------------------------------------
    reply_pcm = b"".join(audio_chunks)
    reply_path = out_dir / "reply.wav"
    if reply_pcm:
        save_wav(reply_path, reply_pcm)

    def ms(t):
        return f"{(t - t_create) * 1000:.0f} ms" if t is not None else "n/a"

    print("\n=== Result ===")
    print(f"status               : {status}")
    print(f"user transcript      : {user_transcript or '(none)'}")
    print(f"model transcript     : {model_transcript or '(none)'}")
    print(
        f"reply audio          : "
        f"{len(reply_pcm) / 2 / SAMPLE_RATE:.2f}s -> {reply_path if reply_pcm else '(none)'}"
    )
    print(f"first transcript text: {ms(t_first_text)}")
    print(f"first audio chunk    : {ms(t_first_audio)}")
    print(f"response done        : {ms(t_done)}")
    if usage is not None:
        print(f"usage                : {usage.model_dump_json(indent=2)}")

    checks = {
        "user speech as text": bool(user_transcript),
        "model reply as text": bool(model_transcript),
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
    p.add_argument("--model", default="gpt-realtime-2.1")
    p.add_argument("--voice", default="marin", help="Realtime output voice")
    p.add_argument("--tts-voice", default="alloy", help="Voice for the input clip")
    p.add_argument("--transcription-model", default="gpt-4o-mini-transcribe")
    p.add_argument("--instructions", default="You are a concise, friendly assistant.")
    p.add_argument(
        "--language",
        help="ISO-639-1 code (e.g. 'it'): sets the input transcription language "
        "and instructs the model to reply in it",
    )
    p.add_argument("--out-dir", default="outputs/realtime")
    p.add_argument(
        "--wait-for-user-transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep listening after response.done until the user transcript arrives",
    )
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    sys.exit(asyncio.run(asyncio.wait_for(run(args), timeout=120)))


if __name__ == "__main__":
    main()
