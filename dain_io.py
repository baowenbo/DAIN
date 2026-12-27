"""Image I/O helpers that work across SciPy / imageio versions."""
from __future__ import absolute_import

import numpy as np

try:
    import imageio.v2 as imageio
except Exception:  # imageio<2.9 or missing v2 shim
    import imageio


def imread(path):
    image = imageio.imread(path)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    return image


def imsave(path, image):
    imageio.imwrite(path, image)
