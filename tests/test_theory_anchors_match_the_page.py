"""The theory cards on coaching panels say what the Theory Reference says.

`utils/theory_anchors.py` feeds the "Understand why" cards and their links into
the Theory Reference. After the page was corrected the cards still said:

- a calibration curve below the diagonal means overconfidence, above it
  underconfidence, and ECE > 0.05 needs attention;
- overlay ICE lines on the PDP, which the app cannot draw;
- sections that do not exist on the page ("Missing Data Mechanisms" under
  Preprocessing, "Scaling", "Corrective Transforms").
"""
import ast
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_CHAPTER_OF = {
    "render_data_quality": "Data Quality & Assumptions",
    "render_feature_engineering": "Feature Engineering & Selection",
    "render_model_families": "Model Families",
    "render_preprocessing": "Preprocessing Theory",
    "render_evaluation": "Evaluation & Validation",
    "render_statistical_testing": "Statistical Testing",
    "render_sensitivity": "Sensitivity & Robustness",
    "render_reporting": "Reporting Standards (TRIPOD)",
}


def _headings_by_chapter():
    """Section titles and tab labels (emoji stripped) of each chapter."""
    with open(os.path.join(ROOT, "pages", "11_Theory_Reference.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name in _CHAPTER_OF):
            continue
        heads = set()
        for n in ast.walk(node):
            if not isinstance(n, ast.Call):
                continue
            if getattr(n.func, "id", None) == "section" and n.args \
                    and isinstance(n.args[0], ast.Constant):
                heads.add(n.args[0].value)
            if getattr(n.func, "attr", None) == "tabs" and n.args \
                    and isinstance(n.args[0], ast.List):
                for e in n.args[0].elts:
                    if isinstance(e, ast.Constant):
                        heads.add(re.sub(r"^[^\w(]+", "", e.value).strip())
        out[_CHAPTER_OF[node.name]] = heads
    return out


def test_every_card_links_to_a_heading_that_exists():
    from utils.theory_anchors import THEORY_ANCHORS
    heads = _headings_by_chapter()
    missing = {k: (a["chapter"], a["section"]) for k, a in THEORY_ANCHORS.items()
               if a["section"] not in heads.get(a["chapter"], set())}
    assert missing == {}, missing


def test_the_calibration_card_reads_the_curve_as_the_page_does():
    from utils.theory_anchors import THEORY_ANCHORS
    text = THEORY_ANCHORS["calibration"]["what_to_look_for"]
    assert "If it bows below, the model is overconfident" not in text
    assert "ECE > 0.05" not in text
    assert "Above it, the predicted risks are too low; below it, too high." in text
    assert "flatter than the diagonal" in text


def test_no_card_tells_the_reader_to_overlay_ice_curves():
    from utils.theory_anchors import THEORY_ANCHORS
    card = " ".join(THEORY_ANCHORS["pdp_ice"].values())
    assert "overlay ICE" not in card and "check ICE lines" not in card
    assert "The app does not draw ICE curves." in card


def test_the_cards_drop_the_claims_the_page_dropped():
    from utils.theory_anchors import THEORY_ANCHORS
    every = " ".join(" ".join(a.values()) for a in THEORY_ANCHORS.values())
    assert "KNN or iterative imputation" not in every
    assert "A 0.1% gap is a red flag" not in every
    assert "essentially noise" not in every
    assert "Box-Cox transforms compress" not in every
