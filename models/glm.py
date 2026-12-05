"""GLM (OLS Linear Regression / Logistic Regression) wrapper.

Both branches are unpenalized maximum-likelihood fits, the GLM of a
statistics package (R's ``lm`` and ``glm(family = binomial)``). The penalized
logistic model is the separate "Logistic Regression" entry in the registry.
"""
import warnings
from typing import Dict, List, Optional, Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression

from models.base import BaseModelWrapper

#: R's glm.fit flags a fitted probability within this distance of 0 or 1
#: ("fitted probabilities numerically 0 or 1 occurred").
_NUMERICALLY_0_OR_1 = 10 * np.finfo(float).eps


def _separation_kind(X: Any, y: Any) -> str:
    """'complete', 'quasi-complete', 'none', or '' when the check could not run."""
    try:
        from ml.model_validity import WARN, PASS, separation
        chk = separation(X.toarray() if hasattr(X, "toarray") else X, y)
    except Exception:
        return ""
    if chk.status == WARN:
        return str(chk.cell)
    return "none" if chk.status == PASS else ""


class GLMWrapper(BaseModelWrapper):
    """Wrapper for OLS Linear Regression (regression) or Logistic Regression (classification)."""

    def __init__(self, task_type: str = 'regression'):
        """
        Initialize GLM wrapper.

        Args:
            task_type: 'regression' or 'classification'
        """
        super().__init__("GLM (OLS)" if task_type == 'regression' else "GLM (Logistic)")
        self.task_type = task_type
        #: Messages about a fit that is not a usable maximum-likelihood fit;
        #: empty when the fit is fine. Shown on Train & Compare.
        self.fit_warnings: List[str] = []

        if task_type == 'regression':
            self.model = LinearRegression()
        else:
            # Unpenalized: `C=np.inf` is scikit-learn's spelling of "no
            # penalty" from 1.8 on (`penalty=` is removed in 1.10). The
            # gradient tolerance is tightened so the coefficients are the
            # converged maximum-likelihood estimates, matching R's glm.
            self.model = LogisticRegression(C=np.inf, tol=1e-8, max_iter=1000,
                                            random_state=42)

    def _logistic_fit_warnings(self, X_train, y_train, caught) -> List[str]:
        """Say why a logistic fit is not a maximum-likelihood fit, if it is not.

        Under complete separation (the predictors classify every training row
        correctly) the maximum-likelihood estimates do not exist: the
        coefficients grow without bound. scikit-learn's lbfgs raises nothing
        there, because the gradient vanishes as the loss reaches zero, so the
        wrapper checks itself, as R's glm does.
        """
        out: List[str] = []
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            out.append(
                "The logistic GLM did not converge within 1,000 iterations, so its "
                "coefficients are not maximum-likelihood estimates.")
        y = np.asarray(y_train)
        if len(np.unique(y)) < 2:
            return out
        proba = self.model.predict_proba(X_train)
        perfect = bool(np.all(self.model.predict(X_train) == y))
        extreme = bool(np.any((proba <= _NUMERICALLY_0_OR_1)
                              | (proba >= 1 - _NUMERICALLY_0_OR_1)))
        if not (perfect or extreme):
            return out
        # Which kind (Albert & Anderson, 1984), from the linear program in
        # `ml.model_validity.separation`: complete when every row can lie
        # strictly on its own side, quasi-complete when some must sit on the
        # boundary. Every training row classified correctly is complete
        # separation by the fitted model itself.
        kind = _separation_kind(X_train, y)
        if kind == "complete" or (perfect and kind not in ("quasi-complete", "none")):
            what = ("separate the two outcomes completely: every training row lies "
                    "strictly on its own side of a dividing line (complete separation)")
        elif kind == "quasi-complete":
            what = ("separate the two outcomes except for training rows that lie on "
                    "the dividing line itself (quasi-complete separation)")
        else:
            out.append(
                "The fit gives some training rows a fitted probability of numerically "
                "0 or 1 although no combination of predictors separates the outcomes, "
                "so its coefficients and odds ratios are very large and unstable. Its "
                "predictions are still reported. The penalized Logistic Regression "
                "model gives stable coefficients.")
            return out
        out.append(
            f"The predictors {what}, so the unpenalized maximum-likelihood "
            "coefficients do not exist: they grow without bound, and the "
            "coefficients and odds ratios reported for this model are not "
            "estimates. Its predictions are still reported. The penalized Logistic "
            "Regression model gives finite coefficients.")
        return out

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            **kwargs) -> Dict[str, Any]:
        """Train the model."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.model.fit(X_train, y_train)
        # Re-emit what was caught: this is a tap on the warning stream.
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.is_fitted = True
        self.fit_warnings = (self._logistic_fit_warnings(X_train, y_train, caught)
                             if self.task_type == 'classification' else [])

        # Calculate validation metrics if available
        val_metric = None
        if X_val is not None and y_val is not None:
            y_val_pred = self.model.predict(X_val)
            if self.task_type == 'regression':
                val_metric = np.sqrt(np.mean((y_val_pred - y_val) ** 2))
            else:
                val_metric = np.mean(y_val_pred == y_val)  # Accuracy

        return {
            'history': {'val_rmse': [val_metric] if val_metric is not None else []},
            'best_val_rmse': val_metric,
            'fit_warnings': list(self.fit_warnings),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Predict class probabilities (for classification)."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        if self.task_type == 'classification' and hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        return None

    def supports_proba(self) -> bool:
        """Check if model supports probability predictions."""
        return self.task_type == 'classification'
