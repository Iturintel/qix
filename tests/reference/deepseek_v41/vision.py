"""Stub for the reference's ``vision.py``. Test-only.

``model.py`` imports ``ViT`` and ``Aligner`` and builds them only when
``vision_n_layers > 0``. The CPU oracle keeps vision off, so constructing either
is an error.
"""


class ViT:
    def __init__(self, *_a, **_k):
        raise NotImplementedError("the CPU oracle runs text only (vision_n_layers = 0)")


class Aligner(ViT):
    pass
