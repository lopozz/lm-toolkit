from lm_toolkit.tasks.tool_call import MobileActions, XLam
from lm_toolkit.train.datasets import AbsTrainDataset, HFChatDataset

# Training datasets keyed by name, so configs can select them by name through
# `dataset: {name: ...}` (see scripts/train/unsloth_lora_finetune.py). A tool-calling
# dataset is one class for the benchmark and the training, registered by its benchmark name.
TRAIN_DATASETS = {
    HFChatDataset.name: HFChatDataset,
    MobileActions.metadata.name: MobileActions,
    XLam.metadata.name: XLam,
}

__all__ = [
    "AbsTrainDataset",
    "HFChatDataset",
    "MobileActions",
    "TRAIN_DATASETS",
    "XLam",
]
