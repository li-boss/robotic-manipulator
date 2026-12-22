"""Keep the original plugin imports while sharing the service's v6 implementation."""
from .yolov8x.waste_vision.top_face import (
    ALGORITHM_VERSION,
    TopFaceLocator,
    diagonal_intersection,
)

__all__ = ["ALGORITHM_VERSION", "TopFaceLocator", "diagonal_intersection"]
