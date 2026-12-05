# Decision curve analysis: ml/calibration.py decision_curve_analysis.
#
# WHAT IT CHECKS. Net benefit at the thresholds 0.01, 0.02, ..., 0.99 for a
# model, for "treat all" and for "treat none":
#   model:     TP / n - FP / n * pt / (1 - pt), a row treated when p >= pt
#   treat all: prevalence - (1 - prevalence) * pt / (1 - pt)
#   treat none: 0
#
# R DEFINITION. Vickers & Elkin (2006), Med Decis Making 26:565-574, the net
# benefit dcurves::dca computes (a patient is "treated" when the risk is at or
# above the threshold). dcurves is not installed; the formula is written out
# in base R. The thresholds are built as 0.01 + (0:98) * 0.01, the same
# floating-point operations NumPy's arange(0.01, 1.0, 0.01) performs, so a risk
# that equals a threshold is compared to the same double in both.
#
# PYTHON PIN. tests/test_calibration_curve_matches_r.py on this branch, against
# main (no fix branch changes this function).
#
# Run: Rscript --vanilla tests/r/decision_curve_reference.R

show <- function(name, x) cat(sprintf("%-12s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

p <- c(0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25,
       0.28, 0.30, 0.30, 0.33, 0.35, 0.38, 0.40, 0.42, 0.45, 0.50,
       0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72,
       0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.93, 0.97, 1.00)
y <- c(0, 0, 0, 0, 1, 0, 0, 0, 1, 0,
       0, 1, 0, 0, 0, 1, 0, 1, 0, 1,
       0, 1, 0, 1, 1, 0, 1, 1, 0, 1,
       1, 1, 0, 1, 1, 1, 1, 1, 0, 1)
n <- length(y)
prev <- mean(y)
pt <- 0.01 + (0:98) * 0.01
nb_model <- vapply(pt, function(t) {
  treat <- p >= t
  sum(treat & y == 1) / n - sum(treat & y == 0) / n * t / (1 - t)
}, 0)
nb_all <- prev - (1 - prev) * pt / (1 - pt)
show("thresholds", pt)
show("model", nb_model)
show("treat all", nb_all)
cat(R.version.string, "\n")
