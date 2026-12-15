"""Generalized zero-shot evaluation over the full set of class anchors."""

import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import BATCH_SIZE
from .model import relation_scores

logger = logging.getLogger(__name__)


def mean_per_class_accuracy(relation, anchors, split, gpu):
    features, labels = split
    loader = DataLoader(TensorDataset(features, labels), batch_size=BATCH_SIZE)
    predictions = []

    for batch_features, _ in loader:
        scores = relation_scores(relation, anchors, batch_features.float().cuda(gpu))
        predictions.extend(scores.max(dim=1)[1].cpu().tolist())

    predictions = np.asarray(predictions)
    labels = labels.numpy()
    correct = predictions == labels
    return np.mean([correct[labels == label].mean() for label in np.unique(labels)])


def evaluate(cooperation, relation, attributes, seen_split, unseen_split, gpu):
    with torch.no_grad():
        anchors = cooperation(torch.from_numpy(attributes).cuda(gpu))
        unseen = mean_per_class_accuracy(relation, anchors, unseen_split, gpu)
        seen = mean_per_class_accuracy(relation, anchors, seen_split, gpu)

    harmonic_mean = 2 * seen * unseen / (seen + unseen)
    logger.info("GZSL | seen=%.4f unseen=%.4f h=%.4f", seen, unseen, harmonic_mean)
    return harmonic_mean


def evaluate_checkpoint(dataset, checkpoint_paths, gpu):
    cooperation_path, relation_path = checkpoint_paths
    logger.info("Loading checkpoints | CM=%s RM=%s", cooperation_path, relation_path)
    location = "cuda:{}".format(gpu)
    cooperation = torch.load(str(cooperation_path), map_location=location).eval()
    relation = torch.load(str(relation_path), map_location=location).eval()

    evaluate(
        cooperation,
        relation,
        dataset.class_attributes,
        dataset.split("test_seen"),
        dataset.split("test_unseen"),
        gpu,
    )
