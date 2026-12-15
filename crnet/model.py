"""Cooperation and relation modules from CRnet."""

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_DIM = 2048


class RelationModule(nn.Module):
    """Score a concatenated class anchor and image feature."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2 * FEATURE_DIM, FEATURE_DIM)
        self.fc2 = nn.Linear(FEATURE_DIM, 1)

    def forward(self, pairs):
        hidden = F.relu(self.fc1(pairs))
        return torch.sigmoid(self.fc2(hidden))


class ExpertModule(nn.Module):
    """Project the offset from one semantic field center."""

    def __init__(self, field_center):
        super().__init__()
        self.field_center = field_center
        self.fc = nn.Linear(field_center.shape[0], FEATURE_DIM)

    def forward(self, attributes):
        return F.relu(self.fc(attributes - self.field_center))


class CooperationModule(nn.Module):
    """Build a visual anchor by summing the expert responses."""

    def __init__(self, field_centers):
        super().__init__()
        self.individuals = nn.ModuleList(
            [ExpertModule(center) for center in field_centers]
        )

    def forward(self, attributes):
        return sum(expert(attributes) for expert in self.individuals)


def relation_scores(relation, anchors, features):
    """Return one score per image and candidate class."""
    batch_size = features.shape[0]
    num_classes = anchors.shape[0]
    anchor_pairs = anchors.unsqueeze(0).expand(batch_size, -1, -1)
    feature_pairs = features.unsqueeze(1).expand(-1, num_classes, -1)
    pairs = torch.cat((anchor_pairs, feature_pairs), dim=2)
    return relation(pairs.view(-1, 2 * FEATURE_DIM)).view(batch_size, num_classes)
