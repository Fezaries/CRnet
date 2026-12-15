"""Hyperparameters from the original dataset-specific training scripts."""

from typing import NamedTuple

BATCH_SIZE = 32
EVALUATION_INTERVAL = 2_000
LOG_INTERVAL = 100
RELATION_LEARNING_RATE = 1e-5


class DatasetConfig(NamedTuple):
    experts: int
    episodes: int
    attribute_scale: int
    cooperation_learning_rate: float
    cooperation_weight_decay: float
    relation_weight_decay: float


DATASETS = {
    "CUB": DatasetConfig(
        experts=4,
        episodes=130_000,
        attribute_scale=1,
        cooperation_learning_rate=1e-5,
        cooperation_weight_decay=1e-5,
        relation_weight_decay=0,
    ),
    "AwA2": DatasetConfig(
        experts=3,
        episodes=250_000,
        attribute_scale=1,
        cooperation_learning_rate=5e-5,
        cooperation_weight_decay=1e-5,
        relation_weight_decay=1e-4,
    ),
    "APY": DatasetConfig(
        experts=3,
        episodes=250_000,
        attribute_scale=100,
        cooperation_learning_rate=5e-5,
        cooperation_weight_decay=1e-5,
        relation_weight_decay=1e-4,
    ),
    "SUN": DatasetConfig(
        experts=12,
        episodes=130_000,
        attribute_scale=100,
        cooperation_learning_rate=5e-5,
        cooperation_weight_decay=1e-6,
        relation_weight_decay=0,
    ),
}
