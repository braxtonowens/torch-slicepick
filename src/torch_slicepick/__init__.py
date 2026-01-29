"""torch-slicepick: pick the most informative tomogram slice (torch-accelerated)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-slicepick")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "C. Braxton Owens"
__email__ = "cbraxtonowens@gmail.com"

from .slicepick import (  # noqa: E402
    extract_slice,
    extract_slice_from_volume,
    pick_slice_index,
    pick_slice_index_from_volume,
)

__all__ = [
    "pick_slice_index",
    "pick_slice_index_from_volume",
    "extract_slice",
    "extract_slice_from_volume",
]
