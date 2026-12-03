"""
Wide ResNet (Zagoruyko & Komodakis 2016) pour petites images, utilisé dans DML (Zhang et al., 2018).

WRN-d-k : profondeur d = 6n + 4, facteur d'élargissement k ; 3 étages de 16k, 32k, 64k filtres.
Blocs pré-activés (BN-ReLU-conv), BN-ReLU final avant le pooling de AgentNetwork.
wide_resnet28_10 : 36.5M paramètres sur CIFAR-100, comme la table 1 de DML.
"""
import tensorflow as tf

from .registry import register_model

L = tf.keras.layers


def _bn_relu(x):
    x = L.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
    return L.ReLU()(x)


def _conv(x, filters, kernel, stride):
    return L.Conv2D(filters, kernel, strides=stride, padding="same",
                    use_bias=False, kernel_initializer="he_normal")(x)


def wide_block(x, filters, stride):
    """Bloc pré-activé : BN-ReLU-conv3x3, BN-ReLU-conv3x3 ; projection 1x1 si la forme change."""
    pre = _bn_relu(x)
    out = _conv(pre, filters, 3, stride)
    out = _conv(_bn_relu(out), filters, 3, 1)
    shortcut = x if (stride == 1 and x.shape[-1] == filters) else _conv(pre, filters, 1, stride)
    return L.Add()([out, shortcut])


def wide_resnet(inputs, depth: int, widen: int, width: float = 1.0):
    """WRN-depth-widen ; width multiplie en plus le nombre de filtres (grand modèle de référence)."""
    if (depth - 4) % 6:
        raise ValueError(f"Wide ResNet : la profondeur doit valoir 6n + 4 (reçu {depth}).")
    n = (depth - 4) // 6

    def scaled(filters):
        return max(1, int(round(filters * width)))

    x = _conv(inputs, scaled(16), 3, 1)
    for stage, filters in enumerate([16 * widen, 32 * widen, 64 * widen]):
        for block in range(n):
            x = wide_block(x, scaled(filters), 2 if stage > 0 and block == 0 else 1)
    return _bn_relu(x)


@register_model("wide_resnet16_4")
def wide_resnet16_4(inputs, width=1.0):
    return wide_resnet(inputs, 16, 4, width)


@register_model("wide_resnet28_2")
def wide_resnet28_2(inputs, width=1.0):
    return wide_resnet(inputs, 28, 2, width)


@register_model("wide_resnet28_10")
def wide_resnet28_10(inputs, width=1.0):
    return wide_resnet(inputs, 28, 10, width)
