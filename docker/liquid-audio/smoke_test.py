"""Exercise the Liquid streaming API using only Python's standard library.

Produces listenable WAVs and a JSON report. Checks transport and nonempty output;
audio quality and transcription correctness still need human review.
"""

import argparse
import base64
import json
from pathlib import Path
import struct
import time
import urllib.request
import wave


def request(base_url, messages, modalities, reset=True):
    payload = {
        "model": "",
        "messages": messages,
        "modalities": modalities,
        "stream": True,
        "max_tokens": 512,
        "reset_context": reset,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    text, pcm, rate, done = [], bytearray(), None, False
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text.append(delta.get("content") or "")
                audio = delta.get("audio")
                if audio:
                    if audio.get("format") != "pcm":
                        raise RuntimeError("Unexpected audio format")
                    current_rate = audio["sample_rate"]
                    if rate is not None and current_rate != rate:
                        raise RuntimeError("Sample rate changed within response")
                    rate = current_rate
                    pcm.extend(base64.b64decode(audio["data"], validate=True))
    if not done:
        raise RuntimeError("Stream ended without [DONE]")
    result = {
        "text": "".join(text),
        "sample_rate": rate,
        "pcm_bytes": len(pcm),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    if "text" in modalities and not result["text"].strip():
        raise RuntimeError("No text returned")
    if "audio" in modalities:
        if not pcm or len(pcm) % 2 or not rate:
            raise RuntimeError("Missing or invalid PCM audio")
        result["peak"] = max(abs(s[0]) for s in struct.iter_unpack("<h", pcm))
        if result["peak"] == 0:
            raise RuntimeError("Audio is entirely silent")
        result["audio_seconds"] = len(pcm) / (2 * rate)
    return result, bytes(pcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/liquid-container-test")
    )
    parser.add_argument(
        "--input-wav",
        type=Path,
        help="Use a real recording for ASR/chat instead of generated TTS",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"base_url": args.base_url, "checks": {}}

    def run(name, messages, modalities, reset=True):
        result, pcm = request(args.base_url, messages, modalities, reset)
        if pcm:
            with wave.open(str(args.output_dir / (name + ".wav")), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(result["sample_rate"])
                wav.writeframes(pcm)
        report["checks"][name] = result
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(name + ": " + json.dumps(result), flush=True)

    def message(role, content):
        return {"role": role, "content": content}

    run(
        "tts",
        [
            message("system", "Perform TTS. Use the UK female voice."),
            message("user", "Please turn on the kitchen lights."),
        ],
        ["audio"],
    )
    source = args.input_wav or args.output_dir / "tts.wav"
    audio = [
        {
            "type": "input_audio",
            "input_audio": {
                "format": "wav",
                "data": base64.b64encode(source.read_bytes()).decode(),
            },
        }
    ]
    run("asr", [message("system", "Perform ASR."), message("user", audio)], ["text"])
    run(
        "interleaved",
        [
            message("system", "Respond with interleaved text and audio."),
            message("user", audio),
        ],
        ["text", "audio"],
    )
    run(
        "continuation",
        [message("user", "What did I just ask you to do?")],
        ["text", "audio"],
        reset=False,
    )
    print("Transport/output checks passed. Review report.json and listen to the WAVs.")


if __name__ == "__main__":
    main()
