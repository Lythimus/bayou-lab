"""The pass rule counts fold seeds as separate tests, so they must give different folds."""
import pytest

import sno2


def _training(n=51, days=40):
    """Sites split by state about as the real ones are, with unequal numbers of days."""
    import pandas as pd
    return pd.DataFrame([{"site": f"s{k:02d}", "state": "LA" if k % 6 == 0 else "TX"}
                         for k in range(n) for _ in range(days + 7 * (k % 11))])


def test_seeds_give_different_folds():
    sno2.check_reshuffled(_training(), [1, 2, 3, 4, 5])


def test_repeated_folds_refused(monkeypatch):
    t = _training()
    same = sno2.folds(t, 1)
    monkeypatch.setattr(sno2, "folds", lambda t, seed: same)
    with pytest.raises(SystemExit, match="not independent"):
        sno2.check_reshuffled(t, [1, 2, 3, 4, 5])
