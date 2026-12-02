"""Tests for post-training complexity coaching (issue #87).

These tests verify the detection functions in ml/model_coach.py that surface
coaching when complex models don't meaningfully beat simple ones.
"""
from ml.model_coach import (
    run_post_training_diagnostics,
    _detect_prefer_simpler,
    _detect_low_overall_performance,
    _detect_high_cv_variance,
)


# ── Prefer Simpler ──────────────────────────────────────────────────────────

def test_prefer_simpler_detected_regression():
    """Ridge within 5% of XGBoost → should trigger prefer-simpler."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.42, 'R2': 0.55}},
        'xgb_reg': {'metrics': {'RMSE': 0.41, 'R2': 0.57}},
    }
    findings = _detect_prefer_simpler(results, 'regression', tolerance=0.05)
    assert len(findings) == 1
    assert findings[0]['id'] == 'train_prefer_simpler'
    assert findings[0]['severity'] == 'warning'
    assert 'Ridge' in findings[0]['finding']
    assert 'reviewer' in findings[0]['finding'].lower()
    meta = findings[0]['metadata']
    assert meta['simple_best_model'] == 'ridge'
    assert meta['complex_best_model'] == 'xgb_reg'


def test_prefer_simpler_not_detected_regression():
    """Ridge much worse than XGBoost → should NOT trigger."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.60, 'R2': 0.30}},
        'xgb_reg': {'metrics': {'RMSE': 0.41, 'R2': 0.57}},
    }
    findings = _detect_prefer_simpler(results, 'regression', tolerance=0.05)
    assert len(findings) == 0


def test_prefer_simpler_detected_classification():
    """Logistic within 5% of LightGBM → should trigger."""
    results = {
        'logreg': {'metrics': {'F1': 0.78, 'Accuracy': 0.80}},
        'lgbm_clf': {'metrics': {'F1': 0.80, 'Accuracy': 0.82}},
    }
    findings = _detect_prefer_simpler(results, 'classification', tolerance=0.05)
    assert len(findings) == 1
    assert findings[0]['id'] == 'train_prefer_simpler'
    assert 'Logistic' in findings[0]['finding']


def test_prefer_simpler_not_detected_classification():
    """Logistic much worse than LightGBM → should NOT trigger."""
    results = {
        'logreg': {'metrics': {'F1': 0.50, 'Accuracy': 0.55}},
        'lgbm_clf': {'metrics': {'F1': 0.80, 'Accuracy': 0.82}},
    }
    findings = _detect_prefer_simpler(results, 'classification', tolerance=0.05)
    assert len(findings) == 0


def test_prefer_simpler_no_simple_models():
    """Only complex models trained → no comparison possible."""
    results = {
        'xgb_reg': {'metrics': {'RMSE': 0.41}},
        'nn': {'metrics': {'RMSE': 0.42}},
    }
    findings = _detect_prefer_simpler(results, 'regression')
    assert len(findings) == 0


def test_prefer_simpler_no_complex_models():
    """Only simple models trained → no comparison possible."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.42}},
        'lasso': {'metrics': {'RMSE': 0.43}},
    }
    findings = _detect_prefer_simpler(results, 'regression')
    assert len(findings) == 0


# ── Low Overall Performance ─────────────────────────────────────────────────

def _r2_by_construction(y_true, y_pred):
    """R² from an independent library, so no expected value is the coach's own."""
    from sklearn.metrics import r2_score
    return float(r2_score(y_true, y_pred))


# What a reader is told, everywhere the finding is printed or exported.
_FINDING_TEXT = ('finding', 'implication', 'recommended_action', 'manuscript_text')


def _all_text(finding):
    return " ".join(str(finding[k]) for k in _FINDING_TEXT)


def test_low_performance_detected_regression():
    """Best R² < 0.15 → triggers, as information rather than a defect."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.90, 'R2': 0.10}},
        'rf': {'metrics': {'RMSE': 0.88, 'R2': 0.12}},
    }
    findings = _detect_low_overall_performance(results, 'regression')
    assert len(findings) == 1
    assert findings[0]['id'] == 'train_low_performance'
    assert findings[0]['severity'] == 'info'


def test_low_performance_not_detected_regression():
    """Best R² >= 0.15 → should NOT trigger."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.50, 'R2': 0.55}},
    }
    findings = _detect_low_overall_performance(results, 'regression')
    assert len(findings) == 0


def test_a_negative_r2_is_flagged_as_worse_than_the_mean():
    """Predictions reversed against the truth: R² = 1 - 40/10 = -3 by construction.

    The old guard `best_r2 < 0: return []` said nothing at all about a model
    whose squared error exceeds the outcome's own variance.
    """
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    r2 = _r2_by_construction(y, [5.0, 4.0, 3.0, 2.0, 1.0])
    assert r2 == -3.0
    results = {'ridge': {'metrics': {'RMSE': 2.83, 'R2': r2}}}
    findings = _detect_low_overall_performance(results, 'regression')
    assert len(findings) == 1
    f = findings[0]
    assert f['id'] == 'train_low_performance'
    assert f['severity'] == 'warning'
    assert 'worse than' in f['finding'] and 'mean' in f['finding']
    assert '-3.000' in f['finding']
    assert 'negative' in f['manuscript_text']
    assert f['metadata']['best_r2'] == -3.0


def test_the_best_r2_decides_even_when_another_model_is_negative():
    """One model below zero and one above: the best one (positive) is reported."""
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    bad = _r2_by_construction(y, [5.0, 4.0, 3.0, 2.0, 1.0])            # -3.0
    good = _r2_by_construction(y, [1.5, 2.0, 3.0, 4.0, 4.5])           # 1 - 0.5/10
    assert good == 0.95
    results = {'a': {'metrics': {'R2': bad}}, 'b': {'metrics': {'R2': good}}}
    assert _detect_low_overall_performance(results, 'regression') == []


def test_a_low_positive_r2_states_the_share_and_does_not_call_it_a_poor_fit():
    """Predictions shrunk to 4% of the way from the mean: pred = 3 + 0.04(y - 3).

    SSE = (1 - 0.04)² · SST, so R² = 1 - 0.9216 = 0.0784 by construction.
    """
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    pred = [3.0 + 0.04 * (v - 3.0) for v in y]
    r2 = _r2_by_construction(y, pred)
    assert abs(r2 - 0.0784) < 1e-12
    results = {'ridge': {'metrics': {'R2': r2}}}
    findings = _detect_low_overall_performance(results, 'regression')
    assert len(findings) == 1
    f = findings[0]
    text = _all_text(f)
    assert '7.8%' in f['finding']
    assert 'R² = 0.078' in f['finding']
    # Not a verdict on the model, and no advice to go back and change it after
    # reading a test-set number.
    assert 'Feature Engineering' not in text
    assert 'feature engineering' not in text.lower()
    assert 'poor' not in text.lower()
    assert 'limited predictive signal' not in text
    assert 'hard to predict' in f['implication']


def test_a_model_without_an_r2_is_not_read_as_a_negative_one():
    """The guard both ways: a missing or non-finite R² is no R², not R² = -1."""
    assert _detect_low_overall_performance(
        {'ridge': {'metrics': {'RMSE': 0.5}}}, 'regression') == []
    assert _detect_low_overall_performance(
        {'ridge': {'metrics': {'R2': float('nan')}}}, 'regression') == []
    # ...and a real R² beside the missing one is still read.
    found = _detect_low_overall_performance(
        {'a': {'metrics': {'RMSE': 0.5}}, 'b': {'metrics': {'R2': 0.05}}},
        'regression')
    assert len(found) == 1 and found[0]['metadata']['best_r2'] == 0.05


def test_low_auc_finding_gives_no_feature_engineering_advice():
    """The classification branch carried the same after-the-test advice."""
    results = {'logreg': {'metrics': {'AUC': 0.55, 'Accuracy': 0.60}}}
    findings = _detect_low_overall_performance(results, 'classification')
    assert len(findings) == 1
    assert 'feature engineering' not in _all_text(findings[0]).lower()


def test_low_performance_detected_classification():
    """Best AUC < 0.60 → should trigger."""
    results = {
        'logreg': {'metrics': {'AUC': 0.55, 'Accuracy': 0.60}},
    }
    findings = _detect_low_overall_performance(results, 'classification')
    assert len(findings) == 1
    assert findings[0]['id'] == 'train_low_performance'


def test_low_performance_not_detected_classification():
    """Best AUC >= 0.60 → should NOT trigger."""
    results = {
        'logreg': {'metrics': {'AUC': 0.75, 'Accuracy': 0.80}},
    }
    findings = _detect_low_overall_performance(results, 'classification')
    assert len(findings) == 0


# ── High CV Variance ────────────────────────────────────────────────────────

def test_cv_variance_detected():
    """CV std exceeds 50% of model performance range → should trigger."""
    results = {
        'ridge': {
            'metrics': {'RMSE': 0.42},
            'cv_results': {'mean': 0.43, 'std': 0.08},
        },
        'xgb_reg': {
            'metrics': {'RMSE': 0.37},
            'cv_results': {'mean': 0.38, 'std': 0.06},
        },
    }
    # range = 0.42 - 0.37 = 0.05; max std = 0.08 > 0.05 * 0.5 = 0.025
    findings = _detect_high_cv_variance(results, 'regression')
    assert len(findings) == 1
    assert findings[0]['id'] == 'train_cv_variance'
    assert findings[0]['severity'] == 'info'


def test_cv_variance_not_detected():
    """CV std small relative to model gap → should NOT trigger."""
    results = {
        'ridge': {
            'metrics': {'RMSE': 0.50},
            'cv_results': {'mean': 0.51, 'std': 0.01},
        },
        'xgb_reg': {
            'metrics': {'RMSE': 0.35},
            'cv_results': {'mean': 0.36, 'std': 0.01},
        },
    }
    # range = 0.50 - 0.35 = 0.15; max std = 0.01 < 0.15 * 0.5 = 0.075
    findings = _detect_high_cv_variance(results, 'regression')
    assert len(findings) == 0


def test_cv_variance_no_cv_results():
    """No CV results → should NOT trigger."""
    results = {
        'ridge': {'metrics': {'RMSE': 0.42}},
        'xgb_reg': {'metrics': {'RMSE': 0.41}},
    }
    findings = _detect_high_cv_variance(results, 'regression')
    assert len(findings) == 0


# ── Full Diagnostic Pipeline ────────────────────────────────────────────────

def test_run_post_training_diagnostics_multiple():
    """Multiple patterns detected at once."""
    results = {
        'ridge': {
            'metrics': {'RMSE': 0.92, 'R2': 0.08},
            'cv_results': {'mean': 0.93, 'std': 0.05},
        },
        'xgb_reg': {
            'metrics': {'RMSE': 0.91, 'R2': 0.09},
            'cv_results': {'mean': 0.92, 'std': 0.04},
        },
    }
    findings = run_post_training_diagnostics(results, 'regression')
    ids = {f['id'] for f in findings}
    # Should detect: prefer_simpler (Ridge ~= XGBoost) AND low_performance (R2 < 0.15)
    # CV variance: range=0.01, max_std=0.05, 0.05 > 0.01*0.5=0.005 → also triggered
    assert 'train_prefer_simpler' in ids
    assert 'train_low_performance' in ids
    assert 'train_cv_variance' in ids


def test_no_triggers_when_complex_clearly_wins():
    """Complex model clearly better, good performance, low CV noise."""
    results = {
        'ridge': {
            'metrics': {'RMSE': 0.50, 'R2': 0.55},
            'cv_results': {'mean': 0.51, 'std': 0.01},
        },
        'xgb_reg': {
            'metrics': {'RMSE': 0.30, 'R2': 0.80},
            'cv_results': {'mean': 0.31, 'std': 0.01},
        },
    }
    findings = run_post_training_diagnostics(results, 'regression')
    # `train_no_bootstrap_ci` is not a complexity trigger: it fires because this
    # call passes no bootstrap_results, which is the case it exists to catch —
    # a point estimate about to be reported with no interval attached.
    assert {f['id'] for f in findings} <= {'train_no_bootstrap_ci'}
