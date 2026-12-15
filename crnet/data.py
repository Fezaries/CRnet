"""Load xlsa17 visual features, class attributes, and proposed splits."""

import numpy as np
import torch
from scipy.io import loadmat


class XlsaDataset:
    def __init__(self, directory, attribute_scale):
        image_data = loadmat(str(directory / "res101.mat"))
        class_data = loadmat(str(directory / "att_splits.mat"))

        # MATLAB labels and split indices are one-based.
        self.features = image_data["features"].T
        self.labels = image_data["labels"].astype(np.int64).ravel() - 1
        self.locations = {
            name: class_data[name + "_loc"].ravel() - 1
            for name in ("trainval", "test_seen", "test_unseen")
        }

        attributes = class_data["original_att"].T * attribute_scale
        self.class_attributes = attributes.astype(np.float32)

    def split(self, name):
        indices = self.locations[name]
        features = torch.from_numpy(self.features[indices])
        labels = torch.from_numpy(self.labels[indices])
        return features, labels
