"""Stub for the reference's ``image_processor.py``. Test-only.

``model.py`` imports four token-type constants from it. The real module pulls in
PIL and network loading for images; the CPU oracle runs text only.
"""
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)
