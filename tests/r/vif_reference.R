# Variance inflation factors: ml/eda_actions.py multicollinearity_vif.
#
# WHAT IT CHECKS. VIF_j = 1 / (1 - R^2_j), R^2_j from the least-squares fit
# (with intercept) of feature j on the other features, after each feature's
# missing values are filled with that feature's median, as the app does. The
# app's "VIF if uncorrelated" baseline, (n - 1) / (n - p), is printed too.
#
# R DEFINITION. The centered VIF car::vif reports for a linear model without
# factor terms (Fox & Monette 1992; car reference manual, vif), computed in base
# R two ways: from stats::lm R^2, and as the diagonal of the inverse correlation
# matrix. car is not installed.
#
# PYTHON PIN. tests/test_eda_diagnostics_match_r.py on this branch, against
# main (no fix branch changes this function).
#
# Run: Rscript --vanilla tests/r/vif_reference.R

show <- function(name, x) cat(sprintf("%-30s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:29
x1 <- 10 * frac(i * 0.6180339887498949 + 0.1)
x2 <- 5 * frac(i * 0.7548776662466927 + 0.3)
x3 <- 0.6 * x1 + 0.4 * x2 + frac(i * 0.5698402909980532 + 0.2)
x4 <- 8 * frac(i * 0.4142135623730951 + 0.05)
x1[c(4, 18)] <- NA     # rows 3 and 17 counting from 0
x4[9] <- NA            # row 8
X <- data.frame(x1, x2, x3, x4)
Xi <- as.data.frame(lapply(X, function(v) { v[is.na(v)] <- median(v, na.rm = TRUE); v }))

vif_lm <- vapply(names(Xi), function(j) {
  r2 <- summary(lm(reformulate(setdiff(names(Xi), j), j), data = Xi))$r.squared
  1 / (1 - r2)
}, 0)
show("VIF via lm R^2 (x1..x4)", vif_lm)
show("VIF via diag(solve(cor))", diag(solve(cor(Xi))))
n <- nrow(Xi); p <- ncol(Xi)
show("baseline (n - 1) / (n - p)", (n - 1) / (n - p))
cat(R.version.string, "\n")
