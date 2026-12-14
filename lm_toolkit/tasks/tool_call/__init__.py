from lm_toolkit.tasks.tool_call.audio_fc_tool_call import AudioFCText
from lm_toolkit.tasks.tool_call.base import (
    AbsToolCallDataset,
    Judge,
    ToolCallMetadata,
)

# Tool-calling datasets keyed by name, so configs can select them by name through
# `tool_call_datasets`.
TOOL_CALL_DATASETS = {dataset.metadata.name: dataset for dataset in (AudioFCText,)}

__all__ = [
    "AbsToolCallDataset",
    "AudioFCText",
    "Judge",
    "TOOL_CALL_DATASETS",
    "ToolCallMetadata",
]
