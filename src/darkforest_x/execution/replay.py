from __future__ import annotations

from collections.abc import Iterable, Iterator

from darkforest_x.domain.bar import Bar


class ReplayStream:
    """Yields validated closed bars one at a time to preserve causal execution semantics."""

    def __init__(self, bars: Iterable[Bar]) -> None:
        self._bars = bars

    def __iter__(self) -> Iterator[Bar]:
        last_close = None
        for bar in self._bars:
            bar.validate()
            if last_close is not None and bar.open_time < last_close:
                raise ValueError("bars must be ordered and non-overlapping")
            last_close = bar.close_time
            yield bar
