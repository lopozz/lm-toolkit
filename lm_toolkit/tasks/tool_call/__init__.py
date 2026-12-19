from lm_toolkit.tasks.tool_call.audio_fc import AudioFCText
from lm_toolkit.tasks.tool_call.mobile_actions import MobileActions
from lm_toolkit.tasks.tool_call.xlam import XLam
from lm_toolkit.tasks.tool_call.base import (
    AbsToolCallDataset,
    Judge,
    ToolCallMetadata,
)

# Tool-calling datasets keyed by name, so configs can select them by name through
# `tool_call_datasets`.
TOOL_CALL_DATASETS = {
    dataset.metadata.name: dataset for dataset in (AudioFCText, MobileActions, XLam)
}

__all__ = [
    "AbsToolCallDataset",
    "AudioFCText",
    "Judge",
    "MobileActions",
    "TOOL_CALL_DATASETS",
    "ToolCallMetadata",
    "XLam",
]
