from __future__ import annotations

from collections.abc import Iterable, Iterator

from darkforest_one.domain.bar import Bar


class ReplayStream:
    """Yield validated closed bars one at a time under strict causal ordering."""

    def __init__(self, bars: Iterable[Bar], *, require_contiguous: bool = True) -> None:
        self._bars = bars
        self._require_contiguous = require_contiguous

    def __iter__(self) -> Iterator[Bar]:
        previous: Bar | None = None
        for bar in self._bars:
            bar.validate()
            if previous is not None:
                if bar.symbol != previous.symbol or bar.timeframe != previous.timeframe:
                    raise ValueError("replay stream cannot mix symbol or timeframe")
                if bar.open_time < previous.close_time:
                    raise ValueError("bars must be ordered and non-overlapping")
                if self._require_contiguous and bar.open_time != previous.close_time:
                    raise ValueError("replay stream contains a gap")
            previous = bar
            yield bar
