from .contract import Contract
from .loader import load_dataset_windows, load_signal
from .splits import (
    ContrastSplit,
    WindowContrastSplit,
    assert_no_group_overlap,
    enumerate_contrast_splits,
    iter_contrast_splits,
    iter_window_contrast_splits,
    make_contrast_split,
    window_random_split,
)
from .windowing import build_windows_for_manifest, make_windows, window_starts

__version__ = "0.0.1"
__all__ = [
    "Contract",
    "ContrastSplit",
    "WindowContrastSplit",
    "assert_no_group_overlap",
    "build_windows_for_manifest",
    "enumerate_contrast_splits",
    "iter_contrast_splits",
    "iter_window_contrast_splits",
    "load_dataset_windows",
    "load_signal",
    "make_contrast_split",
    "make_windows",
    "window_random_split",
    "window_starts",
]
