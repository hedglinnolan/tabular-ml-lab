# Stability-selection screen: ml/feature_selection.py stability_selection, for
# a numeric outcome (lasso), a two-class outcome (L1-penalized logistic) and a
# three-class outcome (L1-penalized multinomial logistic).
#
# WHAT THE APP COMPUTES. Features standardized once (mean 0, SD with divisor n);
# 100 subsamples of half the rows drawn without replacement (NumPy
# RandomState(42)); on each, a fit at one FIXED penalty; a feature's selection
# frequency is the share of subsamples in which it is selected, and features at
# 0.6 or above are kept. All three paths draw the same subsamples (each
# iteration draws the rows, then one integer for the estimator's random_state).
#   Numeric outcome: scikit-learn's Lasso, (1 / (2 n)) ||y - b0 - X b||^2 +
#     alpha ||b||_1 with alpha = 0.01; the outcome is not standardized.
#   Class outcome: scikit-learn's L1 LogisticRegression (saga), which minimizes
#     C * sum(log loss) + ||B||_1 with the intercepts unpenalized (for three or
#     more classes the multinomial log loss, one coefficient vector per class,
#     and the penalty summed over all of them). Divided by n C that is
#       (1 / n) sum(log loss) + lambda ||B||_1,   lambda = 1 / (n C).
#     The app sets C = 1 / (alpha n), so lambda = alpha = 0.01: the same weight
#     on the penalty against the mean loss as the lasso.
#   A feature is selected on a subsample when its coefficient is non-zero
#   (|b| > 1e-10); with three or more classes, when any class's coefficient
#   for it is non-zero.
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
#   (b) independent solvers written in base R select the same features on
#       every subsample: for the lasso, cyclic coordinate descent (Friedman,
#       Hastie & Tibshirani 2010, J Stat Softw 33:1) to a change below 1e-13;
#       for the logistic and multinomial fits, a proximal-Newton step per class
#       (iteratively reweighted least squares, each step a weighted lasso by
#       coordinate descent; the same paper, sections 3 and 4), cycled over the
#       classes to a change below 1e-13. Each logistic solution is certified by
#       its Karush-Kuhn-Tucker conditions (|gradient| <= lambda where a
#       coefficient is 0, gradient = -lambda sign(b) otherwise, intercept
#       gradients 0); the largest violation is printed;
#   (c) the frequencies are the column means of the selection indicators,
#       and the kept set is those at 0.6 or above.
# scikit-learn's saga stops at a looser tolerance than these solvers, so its
# coefficients differ from the certified optima (two classes: up to 0.0035;
# three classes: up to 0.026), and on every subsample it selects the same
# features, with the same zero pattern in every class.
#
# DATA. 60 rows from a low-discrepancy sequence, identical in R and Python;
# tests/r/fixtures/stability_subsamples.csv holds the 100 subsamples
# (0-based row numbers), written by tests/r/fixtures/write_fixtures.py in the
# app's draw order.
#
# PYTHON PIN. tests/test_stability_selection_counts_match_r.py.
#
# Run: Rscript --vanilla tests/r/stability_selection_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-36s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:59
G <- c(0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
       0.4142135623730951, 0.3247179572447460)
X <- sapply(1:5, function(k) frac(i * G[k] + 0.1 * k))
u <- frac(i * 0.8191725133961645 + 0.6)
e <- u - 0.5
y <- 0.2 * (0.4 * X[, 1] - 0.25 * X[, 2] + 0.05 * X[, 3]) + 0.2 * 0.3 * e * 3

Z <- sweep(X, 2, colMeans(X))
Z <- sweep(Z, 2, sqrt(colMeans(Z^2)), "/")          # StandardScaler: divisor n
ALPHA <- 0.01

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

sel <- t(apply(S, 1, function(rows) abs(lasso_cd(Z[rows, ], y[rows], ALPHA)) > 1e-10))
freq <- colMeans(sel)
show("selection count per feature", colSums(sel))
show("selection frequency", freq)
show("kept at >= 0.6 (feature number)", which(freq >= 0.6))
write.csv(sel * 1L, stdout(), row.names = FALSE, quote = FALSE)

# ── Class outcomes: L1-penalized logistic and multinomial at lambda = alpha ──

# Weighted lasso on a working residual r, intercept unpenalized.
wlasso <- function(A, r, w, b0, b, lambda, n, tol) {
  for (inner in 1:100000) {
    d0 <- sum(w * r) / sum(w); b0 <- b0 + d0; r <- r - d0
    moved <- abs(d0)
    for (j in seq_len(ncol(A))) {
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
  list(b0 = b0, b = b)
}

probs <- function(Eta, K) {
  if (K == 2) return(cbind(1 - plogis(Eta[, 2]), plogis(Eta[, 2])))
  E <- exp(Eta - apply(Eta, 1, max))
  E / rowSums(E)
}

# Two classes: one coefficient vector (the second class against the first).
# Three or more: the symmetric multinomial, one vector per class.
l1_fit <- function(A, y, lambda, tol = 1e-13, maxit = 5000) {
  n <- nrow(A); p <- ncol(A); cls <- sort(unique(y)); K <- length(cls)
  Y <- sapply(cls, function(k) as.numeric(y == k))
  free <- if (K == 2) 2 else seq_len(K)
  B <- matrix(0, p, K); b0 <- rep(0, K)
  for (outer in seq_len(maxit)) {
    B_old <- B; b0_old <- b0
    for (k in free) {
      P <- probs(sweep(A %*% B, 2, b0, "+"), K)
      w <- pmax(P[, k] * (1 - P[, k]), 1e-12)
      fit <- wlasso(A, (Y[, k] - P[, k]) / w, w, b0[k], B[, k], lambda, n, tol)
      b0[k] <- fit$b0; B[, k] <- fit$b
    }
    if (max(abs(c(B - B_old, b0 - b0_old))) < tol) break
  }
  P <- probs(sweep(A %*% B, 2, b0, "+"), K)
  Gr <- crossprod(A, P - Y) / n
  kkt <- ifelse(B != 0, abs(Gr + lambda * sign(B)), pmax(abs(Gr) - lambda, 0))[, free, drop = FALSE]
  list(B = B[, free, drop = FALSE], kkt = max(kkt, abs(colMeans(P - Y))[free]))
}

class_screen <- function(tag, yc) {
  fits <- lapply(seq_len(nrow(S)), function(k) l1_fit(Z[S[k, ], ], yc[S[k, ]], ALPHA))
  selc <- t(vapply(fits, function(f) apply(abs(f$B) > 1e-10, 1, any), logical(5)))
  show(paste(tag, "class counts"), table(yc))
  show(paste(tag, "largest KKT violation"), max(vapply(fits, function(f) f$kkt, 0)))
  show(paste(tag, "selection count"), colSums(selc))
  show(paste(tag, "kept at >= 0.6"), which(colMeans(selc) >= 0.6))
  zero <- which(!selc, arr.ind = TRUE)
  zero <- zero[order(zero[, 1], zero[, 2]), , drop = FALSE]
  show(paste(tag, "unselected (subsample, feature)"), t(zero))
}

s <- 3 * (X[, 1] - 0.5) - 2 * (X[, 2] - 0.5) + 0.5 * (X[, 3] - 0.5)
show("lambda = alpha; C = 1 / (alpha n)", c(ALPHA, 1 / (ALPHA * 30)))
class_screen("two-class:", as.numeric(u < plogis(s)))
t3 <- s + 2 * (u - 0.5)
class_screen("three-class:", ifelse(t3 < -0.4, 0, ifelse(t3 < 0.4, 1, 2)))
cat(R.version.string, "\n")
