# Stability selection: ml/feature_selection.py stability_selection, for a
# numeric outcome (lasso) and a two-class outcome (L1-penalized logistic).
#
# WHAT THE APP COMPUTES. Features standardized once (mean 0, SD with divisor n);
# 100 subsamples of half the rows drawn without replacement (NumPy
# RandomState(42)); on each, a fit at a FIXED penalty: a lasso at alpha = 0.01
# for a numeric outcome, an L1-penalized logistic regression at C = 100
# (scikit-learn, saga solver) for a class outcome; a feature's selection
# frequency is the share of subsamples in which its coefficient is non-zero
# (|b| > 1e-10); features at 0.6 or above are kept. Both paths draw the same
# subsamples (each iteration draws the rows, then one integer for the
# estimator's random_state).
#
# scikit-learn's L1 logistic minimizes C * sum(log loss) + ||b||_1 with the
# intercept unpenalized; divided by n C that is
#   (1 / n) sum(log loss) + lambda ||b||_1,   lambda = 1 / (n C) = 1 / 3000
# on a subsample of n = 30. A penalty that small leaves almost every
# coefficient non-zero: on the outcome below, which is unrelated to the
# features by construction, every feature is selected in at least 99 of 100
# subsamples.
#
# A THREE-CLASS OUTCOME IS NOT CHECKED: the app adds the K x p ravelled
# coefficient matrix to a p-vector of counts, which raises on every subsample,
# so stability selection refuses (RuntimeError) for any outcome with more than
# two classes.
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
#       and the kept set is those at 0.6 or above;
#   (d) for the two-class outcome, the same with an L1-penalized logistic
#       solver written in base R: iteratively reweighted least squares, each
#       step a weighted lasso solved by coordinate descent (Friedman, Hastie &
#       Tibshirani 2010, sec. 3), to a change below 1e-13. Each solution is
#       certified by its Karush-Kuhn-Tucker conditions (|gradient_j| <= lambda
#       where b_j = 0, gradient_j = -lambda sign(b_j) otherwise); the largest
#       violation is printed. scikit-learn's saga stops at a looser tolerance,
#       so its coefficients differ from these optima by up to about 4e-4 on
#       this outcome; the selections are the same on every subsample.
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

# ── Two-class outcome: L1-penalized logistic regression at C = 100 ─────────
# The outcome is unrelated to the features: 1 where the same sequence that
# made the noise above falls below one half.
y_cls <- as.numeric(frac(i * 0.8191725133961645 + 0.6) < 0.5)

l1_logistic <- function(A, y, lambda, tol = 1e-13, maxit = 1000) {
  n <- nrow(A); p <- ncol(A); b0 <- 0; b <- rep(0, p)
  for (outer in seq_len(maxit)) {
    eta <- b0 + drop(A %*% b)
    mu <- plogis(eta)
    w <- pmax(mu * (1 - mu), 1e-12)
    r <- (y - mu) / w                      # working response minus current fit
    b0_old <- b0; b_old <- b
    for (inner in 1:100000) {              # weighted lasso, intercept unpenalized
      d0 <- sum(w * r) / sum(w); b0 <- b0 + d0; r <- r - d0
      moved <- abs(d0)
      for (j in seq_len(p)) {
        cj <- sum(w * A[, j]^2) / n
        rho <- sum(w * A[, j] * r) / n + cj * b[j]
        new <- sign(rho) * max(abs(rho) - lambda, 0) / cj
        if (new != b[j]) {
          r <- r - A[, j] * (new - b[j])
          moved <- max(moved, abs(new - b[j]))
          b[j] <- new
        }
      }
      if (moved < tol) break
    }
    if (max(abs(c(b - b_old, b0 - b0_old))) < tol) break
  }
  mu <- plogis(b0 + drop(A %*% b))
  g <- drop(crossprod(A, mu - y)) / n
  kkt <- ifelse(b != 0, abs(g + lambda * sign(b)), pmax(abs(g) - lambda, 0))
  list(b0 = b0, b = b, kkt = max(kkt, abs(mean(mu - y))))
}

fits <- lapply(seq_len(nrow(S)), function(k) {
  rows <- S[k, ]
  l1_logistic(Z[rows, ], y_cls[rows], 1 / (length(rows) * 100))
})
B <- t(vapply(fits, function(f) f$b, numeric(5)))
sel_cls <- abs(B) > 1e-10
show("class outcome: events", sum(y_cls))
show("class outcome: lambda = 1/(30 C)", 1 / (30 * 100))
show("class outcome: largest KKT violation", max(vapply(fits, function(f) f$kkt, 0)))
show("class outcome: selection count", colSums(sel_cls))
show("class outcome: kept at >= 0.6", which(colMeans(sel_cls) >= 0.6))
zero <- which(!sel_cls, arr.ind = TRUE)
show("class outcome: unselected (subsample, feature)", t(zero))
show("class outcome: smallest selected |b|", min(abs(B[sel_cls])))
cat(R.version.string, "\n")
