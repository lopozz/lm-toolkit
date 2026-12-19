from lm_toolkit.train.datasets import AbsTrainDataset, HFChatDataset
from lm_toolkit.train.mobile_actions import MobileActionsTrain
from lm_toolkit.train.xlam import XLamTrain

# Training datasets keyed by name, so configs can select them by name through
# `dataset: {name: ...}` (see scripts/train/unsloth_lora_finetune.py).
TRAIN_DATASETS = {
    dataset.name: dataset for dataset in (HFChatDataset, MobileActionsTrain, XLamTrain)
}

__all__ = [
    "AbsTrainDataset",
    "HFChatDataset",
    "MobileActionsTrain",
    "TRAIN_DATASETS",
    "XLamTrain",
]
