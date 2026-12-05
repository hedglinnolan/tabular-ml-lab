"""The Preprocess page calls MAD-based outlier treatment what it does: capping.

The option was labeled "MAD-based removal", and its help said it "flags"
values, but the operator (`ml.preprocess_operators.OutlierCapping`) removes no
row: it caps every value farther than k × 1.4826 × MAD from the median at that
bound.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _page():
    with open(os.path.join(ROOT, "pages", "05_Preprocess.py"), encoding="utf-8") as fh:
        return fh.read()


def test_the_operator_caps_and_keeps_every_row():
    from ml.preprocess_operators import OutlierCapping
    x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]])
    capper = OutlierCapping(method="mad", params={"threshold": 3.5}).fit(x)
    out = capper.transform(x)
    med = np.median(x)
    bound = med + 3.5 * 1.4826 * np.median(np.abs(x - med))
    assert out.shape == x.shape
    assert out[-1, 0] == bound and np.array_equal(out[:-1], x[:-1])


def test_the_label_and_help_say_capping():
    page = _page()
    assert '"mad": "MAD-based removal"' not in page
    assert '"mad": "MAD-based capping"' in page
    assert "Flags values beyond k × MAD" not in page
    assert "No row is removed." in page
    assert "capped at that bound" in page
