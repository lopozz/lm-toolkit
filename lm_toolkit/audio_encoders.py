"""MTEB wrappers for audio encoders that MTEB does not ship: Voxtral and Parakeet.

Each wrapper loads a local directory (`models/<name>/`), runs only the encoder, and
turns its frame sequence into one vector per clip with a masked mean over the real
(non-padding) frames, like MTEB's own `WhisperAudioWrapper`. That is a probe of what
the encoder keeps in a single averaged vector, not of what a projector sees in the
full frame sequence.

`load_audio_encoder(path)` picks the wrapper from the directory's `config.json`
(`model_type`) and returns None for anything else, so callers can fall through to
other loaders.

    - Voxtral: `models/Voxtral-Mini-3B-2507-encoder/` (the `audio_tower` of the
      Voxtral checkpoint, saved as a standalone `VoxtralEncoder`).
    - Parakeet: `models/parakeet-ctc-0.6b/` (the FastConformer encoder of the CTC
      checkpoint; the small CTC head is loaded and ignored).
    - Qwen3-ASR: `models/Qwen3-ASR-0.6B-encoder/` (the `thinker.audio_tower` of
      Qwen/Qwen3-ASR-0.6B, 0.37 GB, saved with its config and feature extractor).
    - Granite Speech: `models/granite-speech-5.0-470m-turboctc/` (the whole 0.95 GB
      470M CTC checkpoint; its encoder is nearly all of it).
    - GLM-ASR: `models/GLM-ASR-Nano-2512-encoder/` (the `audio_tower` of
      zai-org/GLM-ASR-Nano-2512, 1.27 GB).
    - LFM3-Audio: `models/LFM3-Audio-2B-encoder/` (the `encoder.*` tensors of
      LiquidAI/LFM3-Audio-2B, its config, its feature extractor and a copy of Liquid's
      `feature_extraction_lfm3_audio.py`, plus Liquid's modeling code, which needs
      transformers >= 5.18). Only `Lfm3AudioEncoder` is built, not the 2B model.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ScoringFunction
from mteb.models.modality_collators import AudioCollator
from tqdm.auto import tqdm

SAMPLING_RATE = 16_000


class AudioEncoderWrapper(AbsEncoder):
    """Base class: subclasses turn raw waveforms into `(frames, frame_mask)`."""

    def __init__(
        self,
        path: str | Path,
        device: str | None = None,
        max_audio_length_seconds: float = 30.0,
    ):
        self.path = Path(path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_audio_length_seconds = max_audio_length_seconds
        self.max_samples = int(max_audio_length_seconds * SAMPLING_RATE)
        self.mteb_model_meta = ModelMeta.create_empty(
            {
                "name": self.path.name,
                "revision": "local",
                "modalities": ["audio"],
                "similarity_fn_name": ScoringFunction.COSINE,
            }
        )

    def _encode(
        self, audio_arrays: list[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hidden states `(batch, frames, dim)` and a bool mask `(batch, frames)`."""
        raise NotImplementedError

    def encode(
        self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs
    ):
        if "audio" not in inputs.dataset.features:
            raise ValueError(f"{type(self).__name__} only supports audio inputs.")
        inputs.collate_fn = AudioCollator(
            target_sampling_rate=SAMPLING_RATE, max_samples=self.max_samples
        )
        embeddings = []
        for batch in tqdm(inputs, disable=not kwargs.get("show_progress_bar", True)):
            arrays = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
            with torch.no_grad():
                hidden, mask = self._encode(arrays)
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)
            embeddings.append(pooled.float().cpu())
        return torch.cat(embeddings).numpy()


class VoxtralEncoderWrapper(AudioEncoderWrapper):
    """Voxtral's audio tower (a Whisper-large-style encoder): 30 s windows, 50 frames/s."""

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from transformers import VoxtralEncoder, WhisperFeatureExtractor

        self.model = (
            VoxtralEncoder.from_pretrained(self.path, dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.features = WhisperFeatureExtractor.from_pretrained(self.path)

    def _encode(self, audio_arrays):
        # The encoder needs the full 30 s window (3000 mel frames); the mask keeps
        # only the frames that cover real audio (one encoder frame per 320 samples).
        feats = self.features(
            audio_arrays,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        ).input_features.to(self.device, torch.bfloat16)
        hidden = self.model(feats).last_hidden_state
        n_frames = hidden.shape[1]
        lengths = torch.tensor(
            [min(n_frames, max(1, math.ceil(len(a) / 320))) for a in audio_arrays],
            device=hidden.device,
        )
        mask = torch.arange(n_frames, device=hidden.device)[None] < lengths[:, None]
        return hidden, mask


class ParakeetEncoderWrapper(AudioEncoderWrapper):
    """Parakeet's FastConformer encoder: 80 mel bins, 8x subsampling (12.5 frames/s)."""

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from transformers import AutoFeatureExtractor, ParakeetForCTC

        ctc = ParakeetForCTC.from_pretrained(self.path, dtype=torch.bfloat16)
        self.model = ctc.encoder.to(self.device).eval()
        self.features = AutoFeatureExtractor.from_pretrained(self.path)

    def _encode(self, audio_arrays):
        feats = self.features(
            audio_arrays,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            return_attention_mask=True,
            padding=True,
        ).to(self.device)
        out = self.model(
            feats.input_features.to(torch.bfloat16),
            attention_mask=feats.attention_mask,
        )
        hidden = out.last_hidden_state
        mask = out.attention_mask
        if mask is None:  # keep every frame if the model returned no output mask
            mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        return hidden, mask.bool()


class LFM3EncoderWrapper(AudioEncoderWrapper):
    """LFM3-Audio's encoder (12.5 frames/s), run with Liquid's own modeling code.

    `models/LFM3-Audio-2B-encoder/` holds the encoder tensors and Liquid's remote-code
    files (`modeling_lfm3_audio.py`, ...). They need transformers >= 5.18, and
    `Lfm3AudioEncoder` is built and loaded here without the rest of the 2B model.
    """

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from safetensors.torch import load_file
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        encoder_cls = get_class_from_dynamic_module(
            "modeling_lfm3_audio.Lfm3AudioEncoder", str(self.path)
        )
        config_cls = get_class_from_dynamic_module(
            "configuration_lfm3_audio.Lfm3AudioEncoderConfig", str(self.path)
        )
        config = json.loads((self.path / "config.json").read_text())
        config.pop("model_type")
        self.model = encoder_cls(config_cls(**config))
        # checkpoint names the inner LFM2 model `lfm.lfm.*`; the module calls it `lfm.*`
        state = {
            k.replace("lfm.lfm.", "lfm.", 1): v
            for k, v in load_file(self.path / "model.safetensors").items()
        }
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device, torch.bfloat16).eval()

        # Liquid's feature extractor, loaded from the copy next to the weights
        spec = importlib.util.spec_from_file_location(
            "lfm3_feature_extraction", self.path / "feature_extraction_lfm3_audio.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fe = json.loads((self.path / "feature_extractor.json").read_text())
        fe.pop("feature_extractor_type", None)
        fe.pop("auto_map", None)
        self.features = module.Lfm3AudioFeatureExtractor(**fe)

    def _encode(self, audio_arrays):
        feats = self.features(
            audio_arrays, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        )
        x = feats["input_features"].to(self.device, torch.bfloat16)
        lengths = feats["feature_attention_mask"].sum(-1).to(self.device)
        hidden, out_lengths = self.model(x, lengths)
        mask = (
            torch.arange(hidden.shape[1], device=hidden.device)[None]
            < out_lengths[:, None]
        )
        return hidden, mask


class Qwen3ASREncoderWrapper(AudioEncoderWrapper):
    """Qwen3-ASR's audio tower: 3 stride-2 convolutions (8x), then 18 windowed layers.

    transformers' `Qwen3ASREncoder` returns the valid frames of the whole batch packed
    into one sequence, so they are split back per clip with the same length rule.
    """

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from transformers import (
            Qwen3ASREncoder,
            Qwen3ASREncoderConfig,
            WhisperFeatureExtractor,
        )
        from safetensors.torch import load_file

        config = json.loads((self.path / "config.json").read_text())
        self.model = Qwen3ASREncoder(Qwen3ASREncoderConfig.from_dict(config))
        # the checkpoint's audio tower also holds Qwen's projector (`proj1`, `proj2`);
        # the encoder alone ends at `ln_post`
        state = {
            k: v
            for k, v in load_file(self.path / "model.safetensors").items()
            if not k.startswith(("proj1.", "proj2."))
        }
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device, torch.bfloat16).eval()
        self.chunk = 2 * config["n_window"]  # mel frames per convolution chunk
        self.features = WhisperFeatureExtractor.from_pretrained(self.path)

    def _encode(self, audio_arrays):
        # Pad to a whole number of chunks (1 s = 100 frames per chunk of 100 mel frames)
        feats = self.features(
            audio_arrays,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            return_attention_mask=True,
            padding="longest",
            pad_to_multiple_of=self.chunk * 160,
        )
        x = feats.input_features.to(self.device, torch.bfloat16)
        mel_mask = feats.attention_mask.to(self.device)
        packed = self.model(x, mel_mask).last_hidden_state
        batch = x.shape[0]
        chunk_lens = mel_mask.view(batch, -1, self.chunk).sum(-1)
        counts = self.model._post_cnn_length(chunk_lens).sum(-1)
        clips = torch.split(packed, counts.tolist())
        hidden = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
        mask = (
            torch.arange(hidden.shape[1], device=hidden.device)[None] < counts[:, None]
        )
        return hidden, mask


class GraniteSpeech5EncoderWrapper(AudioEncoderWrapper):
    """IBM Granite Speech 5.0 (470M, CTC): a Conformer with self-conditioned CTC.

    The encoder includes the mid-layer CTC head the model feeds back into its hidden
    states; only the final CTC output layer is unused here. The whole checkpoint
    (0.95 GB) is the encoder plus tokenizer files.
    """

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from transformers import GraniteSpeech5FeatureExtractor, GraniteSpeech5ForCTC

        self.model = (
            GraniteSpeech5ForCTC.from_pretrained(self.path, dtype=torch.bfloat16)
            .encoder.to(self.device)
            .eval()
        )
        fe = json.loads((self.path / "processor_config.json").read_text())[
            "feature_extractor"
        ]
        fe.pop("feature_extractor_type", None)
        self.features = GraniteSpeech5FeatureExtractor(**fe)

    def _encode(self, audio_arrays):
        feats = self.features(
            audio_arrays, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        )
        out = self.model(
            feats["input_features"].to(self.device, torch.bfloat16),
            attention_mask=feats["attention_mask"].to(self.device),
        )
        hidden = out.last_hidden_state
        mask = out.attention_mask
        if mask is None:
            mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        return hidden, mask.bool()


class GlmAsrEncoderWrapper(AudioEncoderWrapper):
    """GLM-ASR-Nano's audio tower (a Whisper-large-style encoder): 30 s windows, 50 frames/s.

    Like Voxtral, the clip is padded to the full 30 s window and only the frames that
    cover real audio (one per 320 samples) are pooled.
    """

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        from safetensors.torch import load_file
        from transformers import (
            GlmAsrEncoder,
            GlmAsrEncoderConfig,
            WhisperFeatureExtractor,
        )

        config = json.loads((self.path / "config.json").read_text())
        self.model = GlmAsrEncoder(GlmAsrEncoderConfig.from_dict(config))
        self.model.load_state_dict(
            load_file(self.path / "model.safetensors"), strict=True
        )
        self.model.to(self.device, torch.bfloat16).eval()
        fe = json.loads((self.path / "processor_config.json").read_text())[
            "feature_extractor"
        ]
        fe.pop("feature_extractor_type", None)
        self.features = WhisperFeatureExtractor(**fe)

    def _encode(self, audio_arrays):
        feats = self.features(
            audio_arrays,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        ).input_features.to(self.device, torch.bfloat16)
        hidden = self.model(feats).last_hidden_state
        n_frames = hidden.shape[1]
        lengths = torch.tensor(
            [min(n_frames, max(1, math.ceil(len(a) / 320))) for a in audio_arrays],
            device=hidden.device,
        )
        mask = torch.arange(n_frames, device=hidden.device)[None] < lengths[:, None]
        return hidden, mask


# `model_type` in the directory's config.json -> wrapper
ENCODERS = {
    "voxtral_encoder": VoxtralEncoderWrapper,
    "parakeet_ctc": ParakeetEncoderWrapper,
    "parakeet_encoder": ParakeetEncoderWrapper,
    "lfm3_audio_encoder": LFM3EncoderWrapper,
    "qwen3_asr_audio_encoder": Qwen3ASREncoderWrapper,
    "granite_speech5_ctc": GraniteSpeech5EncoderWrapper,
    "glmasr_encoder": GlmAsrEncoderWrapper,
}


def load_audio_encoder(path: str | Path, **kwargs) -> AudioEncoderWrapper | None:
    """The wrapper for a local audio-encoder directory, or None if it isn't one."""
    config = Path(path) / "config.json"
    if not config.is_file():
        return None
    cls = ENCODERS.get(json.loads(config.read_text()).get("model_type"))
    return cls(path, **kwargs) if cls else None
