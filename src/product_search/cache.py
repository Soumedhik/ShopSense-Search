"""Caching utilities for the product search engine."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import gc
import numpy as np


class MemoryOptimizedCache:
    """A simple least-recently-used cache tailored for numpy arrays."""

    def __init__(self, max_size: int = 10_000) -> None:
        self.cache: Dict[Tuple[int, ...], np.ndarray] = {}
        self.access_times: Dict[Tuple[int, ...], int] = {}
        self.max_size = max_size
        self._time = 0

    def get(self, key: Tuple[int, ...]) -> Optional[np.ndarray]:
        if key in self.cache:
            self.access_times[key] = self._time
            self._time += 1
            return self.cache[key]
        return None

    def put(self, key: Tuple[int, ...], value: np.ndarray) -> None:
        if len(self.cache) >= self.max_size:
            lru_key = min(self.access_times.items(), key=lambda item: item[1])[0]
            del self.cache[lru_key]
            del self.access_times[lru_key]

        self.cache[key] = value
        self.access_times[key] = self._time
        self._time += 1

    def clear(self) -> None:
        self.cache.clear()
        self.access_times.clear()
        gc.collect()
