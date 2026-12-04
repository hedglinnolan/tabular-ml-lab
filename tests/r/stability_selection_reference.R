# Stability selection: ml/feature_selection.py stability_selection (regression).
#
# WHAT THE APP COMPUTES. Features standardized once (mean 0, SD with divisor n);
# 100 subsamples of half the rows drawn without replacement (NumPy
# RandomState(42)); on each, a lasso at the FIXED penalty alpha = 0.01; a
# feature's selection frequency is the share of subsamples in which its
# coefficient is non-zero (|b| > 1e-10); features at 0.6 or above are kept.
#
# WHAT IS NOT CHECKED, AND WHY. This is not the procedure stabs::stabsel
# implements (Meinshausen & Buhlmann 2010; Shah & Samworth 2013): stabsel
# chooses the penalty on each subsample so that q variables enter, and sets
# the threshold from a bound on the expected number of false selections
# (PFER). The app fixes the penalty and the threshold and bounds nothing, so no
# R package reproduces its output and no error-rate claim can be checked.
#
# WHAT IT CHECKS. Given the app's own subsamples (fixture), that
#   (a) each subsample is half the rows, without repeats;
#   (b) an independent lasso solver selects the same features on every
#       subsample: cyclic coordinate descent (Friedman, Hastie & Tibshirani
#       2010, J Stat Softw 33:1) written in base R for scikit-learn's Lasso
#       objective, (1 / (2 n)) ||y - b0 - X b||^2 + alpha ||b||_1, solved to
#       a change below 1e-13;
#   (c) the frequencies are the column means of the selection indicators,
#       and the kept set is those at 0.6 or above.
#
# DATA. 60 rows from a low-discrepancy sequence, identical in R and Python;
# tests/r/fixtures/stability_subsamples.csv holds the 100 subsamples
# (0-based row numbers), written by tests/r/fixtures/write_fixtures.py in the
# app's draw order.
#
# PYTHON PIN. tests/test_stability_selection_counts_match_r.py on this branch,
# against main.
#
# Run: Rscript --vanilla tests/r/stability_selection_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-32s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:59
G <- c(0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
       0.4142135623730951, 0.3247179572447460)
X <- sapply(1:5, function(k) frac(i * G[k] + 0.1 * k))
e <- frac(i * 0.8191725133961645 + 0.6) - 0.5
y <- 0.2 * (0.4 * X[, 1] - 0.25 * X[, 2] + 0.05 * X[, 3]) + 0.2 * 0.3 * e * 3

Z <- sweep(X, 2, colMeans(X))
Z <- sweep(Z, 2, sqrt(colMeans(Z^2)), "/")          # StandardScaler: divisor n

lasso_cd <- function(A, b, alpha, tol = 1e-13, maxit = 1e6) {
  n <- nrow(A)
  A <- sweep(A, 2, colMeans(A))                     # the intercept, profiled out
  r <- b - mean(b)
  w <- rep(0, ncol(A))
  cn <- colSums(A^2) / n
  for (it in seq_len(maxit)) {
    moved <- 0
    for (j in seq_len(ncol(A))) {
      rho <- sum(A[, j] * r) / n + cn[j] * w[j]
      new <- sign(rho) * max(abs(rho) - alpha, 0) / cn[j]
      if (new != w[j]) {
        r <- r - A[, j] * (new - w[j])
        moved <- max(moved, abs(new - w[j]))
        w[j] <- new
      }
    }
    if (moved < tol) break
  }
  w
}

S <- as.matrix(read.csv(file.path(here, "fixtures", "stability_subsamples.csv"))) + 1
stopifnot(nrow(S) == 100, ncol(S) == 30, all(apply(S, 1, function(r) !anyDuplicated(r))),
          all(S >= 1 & S <= 60))
show("subsamples, rows per subsample", dim(S))

sel <- t(apply(S, 1, function(rows) abs(lasso_cd(Z[rows, ], y[rows], 0.01)) > 1e-10))
freq <- colMeans(sel)
show("selection count per feature", colSums(sel))
show("selection frequency", freq)
show("kept at >= 0.6 (feature number)", which(freq >= 0.6))
write.csv(sel * 1L, stdout(), row.names = FALSE, quote = FALSE)
cat(R.version.string, "\n")
