from __future__ import annotations

import pandas as pd


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a minimal feature set for modeling."""
    out = df.copy()

    if "fecha" in out.columns:
        dates = pd.to_datetime(out["fecha"], errors="coerce")
        out["mes"] = dates.dt.month
        out["dia_semana"] = dates.dt.dayofweek

    if "importe" in out.columns:
        out["importe_abs"] = out["importe"].abs()
        out["importe_7d_media"] = out["importe"].rolling(window=7, min_periods=1).mean()

    return out
