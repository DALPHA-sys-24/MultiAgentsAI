"""
InceptionV1 / GoogLeNet (Szegedy et al. 2015) pour petites images, utilisé dans DML (Zhang et al., 2018).

Version CIFAR : le stem ImageNet (conv 7x7 stride 2, max-pools) est remplacé par une conv 3x3 de stride 1
à 192 filtres ; les 9 modules Inception (3a ... 5b) et leurs filtres sont ceux de l'article, avec BatchNorm.
Deux max-pools de stride 2 (après 3b et 4e) : 32x32 -> 16x16 -> 8x8.
"""
import tensorflow as tf

from .layers import conv_bn
from .registry import register_model

L = tf.keras.layers

# (1x1, 3x3 réduction, 3x3, 5x5 réduction, 5x5, pool 1x1) de chaque module ; "pool" = max-pool de stride 2
INCEPTION_V1_MODULES = [
    (64, 96, 128, 16, 32, 32),        # 3a
    (128, 128, 192, 32, 96, 64),      # 3b
    "pool",
    (192, 96, 208, 16, 48, 64),       # 4a
    (160, 112, 224, 24, 64, 64),      # 4b
    (128, 128, 256, 24, 64, 64),      # 4c
    (112, 144, 288, 32, 64, 64),      # 4d
    (256, 160, 320, 32, 128, 128),    # 4e
    "pool",
    (256, 160, 320, 32, 128, 128),    # 5a
    (384, 192, 384, 48, 128, 128),    # 5b
]


def inception_module(x, n1, n3_reduce, n3, n5_reduce, n5, pool_proj):
    """Quatre branches concaténées : 1x1 ; 1x1 -> 3x3 ; 1x1 -> 5x5 ; max-pool 3x3 -> 1x1."""
    b1 = conv_bn(x, n1, 1)
    b3 = conv_bn(conv_bn(x, n3_reduce, 1), n3, 3)
    b5 = conv_bn(conv_bn(x, n5_reduce, 1), n5, 5)
    bp = conv_bn(L.MaxPooling2D(3, strides=1, padding="same")(x), pool_proj, 1)
    return L.Concatenate()([b1, b3, b5, bp])


def inception_v1(inputs, width: float = 1.0):
    def scaled(filters):
        return max(1, int(round(filters * width)))

    x = conv_bn(inputs, scaled(192), 3, 1)
    for module in INCEPTION_V1_MODULES:
        if module == "pool":
            x = L.MaxPooling2D(3, strides=2, padding="same")(x)
        else:
            x = inception_module(x, *map(scaled, module))
    return x


@register_model("inceptionv1")
def inceptionv1(inputs, width=1.0):
    return inception_v1(inputs, width=width)
