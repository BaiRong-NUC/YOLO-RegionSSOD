from copy import deepcopy

import torch

from experiments.p3_detail.head_context import ContextClassifier


def test_context_classifier_uses_neighbors_only_in_spatial_arm():
    classifier = torch.nn.Conv2d(128, 10, 1)
    features = torch.ones(1, 128, 5, 5)
    changed = features.clone()
    changed[:, :, 1, 2] = 4
    for spatial in (False, True):
        branch = ContextClassifier(deepcopy(classifier), spatial)
        with torch.no_grad():
            torch.testing.assert_close(branch(features), classifier(features), rtol=0, atol=0)
            branch.delta.weight[:, 128:].fill_(1)
            difference = (branch(features) - branch(changed))[..., 2, 2]
            assert bool(difference.abs().max() > 0) == spatial
