"""Episodic training with a shared loop for all supported datasets."""

import logging

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    BATCH_SIZE,
    EVALUATION_INTERVAL,
    LOG_INTERVAL,
    RELATION_LEARNING_RATE,
)
from .evaluate import evaluate
from .model import CooperationModule, RelationModule, relation_scores

logger = logging.getLogger(__name__)


def train(dataset, config, checkpoint_paths, gpu):
    train_features, train_labels = dataset.split("trainval")
    seen_split = dataset.split("test_seen")
    unseen_split = dataset.split("test_unseen")
    attributes = dataset.class_attributes

    train_data = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    seen_attributes = np.unique(attributes[train_labels.numpy()], axis=0)
    kmeans = KMeans(n_clusters=config.experts, random_state=1337).fit(seen_attributes)
    field_centers = torch.from_numpy(kmeans.cluster_centers_).float().cuda(gpu)
    cooperation = CooperationModule(field_centers).cuda(gpu)
    relation = RelationModule().cuda(gpu)

    cooperation_optimizer = torch.optim.Adam(
        cooperation.parameters(),
        lr=config.cooperation_learning_rate,
        weight_decay=config.cooperation_weight_decay,
    )
    relation_optimizer = torch.optim.Adam(
        relation.parameters(),
        lr=RELATION_LEARNING_RATE,
        weight_decay=config.relation_weight_decay,
    )
    criterion = nn.MSELoss().cuda(gpu)

    logger.info(
        "Training | episodes=%d batch_size=%d experts=%d samples=%d",
        config.episodes,
        BATCH_SIZE,
        config.experts,
        len(train_data),
    )
    logger.info(
        "Adam | cm_lr=%g rm_lr=%g cm_weight_decay=%g rm_weight_decay=%g",
        config.cooperation_learning_rate,
        RELATION_LEARNING_RATE,
        config.cooperation_weight_decay,
        config.relation_weight_decay,
    )
    best_h = 0.0

    for episode in range(1, config.episodes + 1):
        # Each episode draws the first batch from a fresh shuffle.
        batch_features, batch_labels = next(iter(train_loader))
        labels = batch_labels.tolist()
        class_ids = list(dict.fromkeys(labels))
        class_indices = {label: index for index, label in enumerate(class_ids)}
        target_indices = torch.LongTensor([class_indices[label] for label in labels])

        batch_features = batch_features.float().cuda(gpu)
        anchors = cooperation(torch.from_numpy(attributes[class_ids]).cuda(gpu))
        scores = relation_scores(relation, anchors, batch_features)
        targets = torch.zeros(len(labels), len(class_ids))
        targets.scatter_(1, target_indices.view(-1, 1), 1)
        loss = criterion(scores, targets.cuda(gpu))

        cooperation.zero_grad()
        relation.zero_grad()
        loss.backward()
        cooperation_optimizer.step()
        relation_optimizer.step()

        if episode % LOG_INTERVAL == 0:
            logger.info(
                "Episode %d/%d | loss=%.4f", episode, config.episodes, loss.item()
            )

        if episode % EVALUATION_INTERVAL == 0:
            logger.info("Evaluating | episode=%d", episode)
            harmonic_mean = evaluate(
                cooperation, relation, attributes, seen_split, unseen_split, gpu
            )
            if harmonic_mean > best_h:
                best_h = harmonic_mean
                cooperation_path, relation_path = checkpoint_paths
                torch.save(cooperation, str(cooperation_path))
                torch.save(relation, str(relation_path))
                logger.info(
                    "Saved checkpoints | episode=%d h=%.4f CM=%s RM=%s",
                    episode,
                    best_h,
                    cooperation_path,
                    relation_path,
                )
