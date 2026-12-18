"""Turn the best checkpoint of a training run into quantized GGUF models.

    uv run python scripts/export_gguf.py outputs/trainer_output/<run>

Steps, all done by llama.cpp's own tools:
    1. `convert_lora_to_gguf.py`  adapter checkpoint        -> adapter.gguf
    2. `convert_hf_to_gguf.py`    base model (Hugging Face) -> base f16 GGUF (temporary)
    3. `llama-export-lora`        base f16 + adapter        -> model-F16.gguf (merged)
    4. `llama-quantize`           model-F16.gguf            -> model-<TYPE>.gguf

The files go to `models/<model name>[-<suffix>]/`, e.g. `models/functiongemma-270m-it-lora/`. Step 3 and 4 need two llama.cpp binaries that the
usual build of `llama-server` does not produce; if they are missing the script says how to
build them.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
BINARIES = ("llama-export-lora", "llama-quantize")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "run", type=Path, help="Folder of a run, with `checkpoint-*` inside."
    )
    parser.add_argument(
        "--quant",
        nargs="+",
        default=["Q8_0", "Q4_K_M"],
        help="Quantization types of `llama-quantize` (default: %(default)s).",
    )
    parser.add_argument(
        "--suffix",
        help="Added to the name of the model in the folder name: `<model>-<suffix>`.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write into the output folder even if it already holds GGUF files.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--llama-cpp", type=Path, default=ROOT / "llama.cpp")
    return parser.parse_args()


def best_checkpoint(run: Path) -> Path:
    """The checkpoint the Trainer kept as the best, else the last one."""
    checkpoints = sorted(
        run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])
    )
    if not checkpoints:
        sys.exit(f"No `checkpoint-*` folder in {run}.")
    # The state of the last checkpoint knows the best one. The path stored in it is the
    # one of the machine and moment of the run, so only its folder name is used.
    state = json.loads((checkpoints[-1] / "trainer_state.json").read_text())
    best = state.get("best_model_checkpoint")
    if best and (run / Path(best).name).is_dir():
        return run / Path(best).name
    return checkpoints[-1]


def run_step(title: str, command: list[object]) -> None:
    print(f"\n== {title}\n   {' '.join(map(str, command))}", flush=True)
    subprocess.run([str(part) for part in command], check=True)


def main() -> None:
    args = parse_args()
    llama = args.llama_cpp.resolve()
    bin_dir = llama / "build" / "bin"
    missing = [name for name in BINARIES if not (bin_dir / name).exists()]
    if missing:
        sys.exit(
            f"Missing in {bin_dir}: {', '.join(missing)}. Build them with:\n"
            f"  cmake --build {llama / 'build'} --target {' '.join(BINARIES)} -j"
        )

    checkpoint = best_checkpoint(args.run)
    adapter_config = json.loads((checkpoint / "adapter_config.json").read_text())
    base_id = adapter_config["base_model_name_or_path"]
    name = base_id.split("/")[-1] + (f"-{args.suffix}" if args.suffix else "")
    out = args.output_dir / name
    if list(out.glob("*.gguf")) and not args.overwrite:
        sys.exit(
            f"{out} already holds GGUF files. Use another --suffix, or --overwrite."
        )
    out.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint: {checkpoint}\nbase model: {base_id}\noutput:     {out}")

    base_dir = snapshot_download(base_id)
    python = sys.executable
    adapter = out / "adapter.gguf"
    merged = out / "model-F16.gguf"

    run_step(
        "adapter -> GGUF",
        [
            python,
            llama / "convert_lora_to_gguf.py",
            checkpoint,
            "--base",
            base_dir,
            "--outfile",
            adapter,
        ],
    )
    with tempfile.TemporaryDirectory() as tmp:
        base_gguf = Path(tmp) / "base-F16.gguf"
        run_step(
            "base model -> f16 GGUF",
            [
                python,
                llama / "convert_hf_to_gguf.py",
                base_dir,
                "--outtype",
                "f16",
                "--outfile",
                base_gguf,
            ],
        )
        run_step(
            "merge the adapter into the base",
            [
                bin_dir / "llama-export-lora",
                "-m",
                base_gguf,
                "--lora",
                adapter,
                "-o",
                merged,
            ],
        )
    for quant in args.quant:
        run_step(
            f"quantize to {quant}",
            [bin_dir / "llama-quantize", merged, out / f"model-{quant}.gguf", quant],
        )

    print("\nDone:")
    for path in sorted(out.glob("*.gguf")):
        print(f"  {path}  {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
