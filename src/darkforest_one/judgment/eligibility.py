from __future__ import annotations

from datetime import datetime

import pandas as pd


def complete_pairs(
    frame: pd.DataFrame,
    *,
    latest_close_time: datetime,
    max_holding_bars: int,
) -> tuple[pd.DataFrame, int]:
    if frame.empty:
        raise ValueError("P2 requires at least one candidate/control pair")
    deadlines = pd.to_datetime(frame["bar_close_time"], utc=True) + pd.Timedelta(
        minutes=15 * max_holding_bars
    )
    complete_rows = deadlines <= pd.Timestamp(latest_close_time)
    pair_completion = complete_rows.groupby(frame["candidate_id"].astype(str)).all()
    complete_ids = set(pair_completion.loc[pair_completion].index)
    complete = frame.loc[frame["candidate_id"].astype(str).isin(complete_ids)].copy()
    complete = complete.reset_index(drop=True)
    candidate_count = int((frame["sample_kind"].astype(str) == "candidate").sum())
    censored_pair_count = candidate_count - len(complete_ids)
    if len(complete) != 2 * len(complete_ids):
        raise ValueError("P2 complete labels must retain exact candidate/control pairs")
    return complete, censored_pair_count
