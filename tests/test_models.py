"""Architectures : chaque modèle enregistré se construit, et ceux de DML ont la taille de sa table 1."""
import pytest
import tensorflow as tf

from collaborative_learning.models import AgentNetwork, available_models


@pytest.mark.parametrize("arch", ["inceptionv1", "wide_resnet16_4", "wide_resnet28_2", "mobilenetv1"])
def test_new_architectures_build_on_small_images(arch):
    for shape, classes in [((32, 32, 3), 100), ((28, 28, 1), 10)]:
        agent = AgentNetwork(arch=arch, num_classes=classes)
        agent.build((None, *shape))
        probs = agent(tf.zeros((2, *shape)))
        assert probs.shape == (2, classes)


@pytest.mark.parametrize("arch, millions", [("resnet32", 0.5), ("mobilenetv1", 3.3), ("wide_resnet28_10", 36.5)])
def test_dml_architectures_match_table_1(arch, millions):
    """Nombre de paramètres sur CIFAR-100 (Zhang et al. 2018, table 1), à 0.1M près."""
    agent = AgentNetwork(arch=arch, num_classes=100)
    agent.build((None, 32, 32, 3))
    assert abs(agent.count_params() / 1e6 - millions) < 0.1


def test_width_scales_new_architectures():
    """width (grand modèle de référence) agrandit aussi les nouvelles architectures."""
    sizes = []
    for width in (1.0, 1.5):
        agent = AgentNetwork(arch="wide_resnet16_4", num_classes=10, width=width)
        agent.build((None, 32, 32, 3))
        sizes.append(agent.count_params())
    assert sizes[1] > 2 * sizes[0]


def test_dml_pairs_are_registered():
    names = set(available_models())
    assert {"resnet32", "mobilenetv1", "wide_resnet28_10", "inceptionv1"} <= names
