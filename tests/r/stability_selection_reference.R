# Stability selection: ml/feature_selection.py stability_parameters,
# stability_selection and the per-subsample path rules (_first_q_on_path,
# _lars_selected, _logistic_selected).
#
# WHAT THE APP COMPUTES (Meinshausen & Buhlmann 2010, with the parameters of
# the R package stabs 0.7-1, sampling.type = "MB", assumption = "none"):
#   * two of q, cutoff and PFER are chosen and the third derived:
#       q = floor(sqrt(PFER * (2 * cutoff - 1) * p)), the achieved bound
#       q^2 / ((2 * cutoff - 1) * p) (stabs' stabsel_parameters);
#   * 100 subsamples of floor(n / 2) rows without replacement (NumPy
#     RandomState(42); the fixture holds them);
#   * on each, features standardized on its rows (mean 0, SD divisor n, as
#     glmnet and lars do), and the lasso path followed until q variables have
#     entered, by stabs' conservative rule (glmnet.lasso, pmax = q): at most q
#     variables may ever have been non-zero; the selected set is the non-zero
#     set at the last path point before a (q+1)-th would enter; variables
#     entering at the same point enter together, and none of them if together
#     they exceed q;
#   * numeric outcome: the exact lasso path (LARS with the lasso step);
#     two classes: the L1-penalized logistic path; three or more: the
#     L1-penalized multinomial path, a variable entering once any class uses
#     it. The logistic paths are evaluated on a grid: lambda_max (the penalty
#     at which the first variable enters, max |mean(x_j (y_k - mean(y_k)))|)
#     times 10^(-k/50), k = 1..150, stopping once more than q have entered;
#   * stable set: selection frequency >= cutoff.
#
# R DEFINITIONS USED (base R; stabs, glmnet and lars are not installed):
#   * stabsel_parameters: written out from stabs' source (R/stabsel.R).
#   * LARS-lasso: Efron, Hastie, Johnstone & Tibshirani (2004), Ann Stat
#     32:407-499, algorithm LARS with the lasso modification (section 3.1),
#     written out below; its breakpoints are the exact lasso path.
#   * L1 logistic and multinomial: a proximal-Newton step per class, each a
#     weighted lasso by coordinate descent (Friedman, Hastie & Tibshirani 2010,
#     J Stat Softw 33:1, sections 3-4), warm-started along the grid, solved to
#     a coefficient change below 1e-13 and certified at every grid point by
#     its Karush-Kuhn-Tucker conditions (the largest violation is printed).
#     The app solves the same problems with a different algorithm (active-set
#     Newton), so agreement is between two independent solvers.
#
# DATA. 60 rows, 20 features frac(i * sqrt(prime_k) + 0.1 k), identical in R
# and Python; tests/r/fixtures/stability_subsamples.csv holds the app's 100
# subsamples (0-based rows). Cutoff 0.75 and PFER 1 give q = 3 and a bound of
# 0.9.
#
# PYTHON PIN. tests/test_stability_selection_counts_match_r.py: the parameters,
# every subsample's selected set (printed below as a bitmask, feature j
# counting 2^(j-1)), the counts and the stable sets.
#
# Run: Rscript --vanilla tests/r/stability_selection_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-38s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

# ── stabs' stabsel_parameters, assumption "none" ─────────────────────────────
stabsel_parameters <- function(p, cutoff = NULL, q = NULL, PFER = NULL) {
  if (is.null(cutoff)) cutoff <- min(1, (q^2 / (PFER * p) + 1) / 2)
  if (is.null(q)) q <- floor(sqrt(PFER * (2 * cutoff - 1) * p))
  list(q = q, cutoff = cutoff, bound = q^2 / p / (2 * cutoff - 1))
}
show("p=20 cutoff .75 PFER 1: q, cutoff, bound", unlist(stabsel_parameters(20, cutoff = 0.75, PFER = 1)))
show("p=50 cutoff .75 PFER 1: q, cutoff, bound", unlist(stabsel_parameters(50, cutoff = 0.75, PFER = 1)))
show("p=10 cutoff .9 PFER 2: q, cutoff, bound", unlist(stabsel_parameters(10, cutoff = 0.9, PFER = 2)))
show("p=20 q 4 PFER 1: q, cutoff, bound", unlist(stabsel_parameters(20, q = 4, PFER = 1)))
show("p=20 q 3 cutoff .8: q, cutoff, bound", unlist(stabsel_parameters(20, cutoff = 0.8, q = 3)))

# ── path rules ──────────────────────────────────────────────────────────────
standardize <- function(X) {
  Xc <- sweep(X, 2, colMeans(X))
  sd <- sqrt(colMeans(Xc^2))
  Z <- matrix(0, nrow(X), ncol(X))
  ok <- sd > 0
  Z[, ok] <- sweep(Xc[, ok, drop = FALSE], 2, sd[ok], "/")
  Z
}

first_q <- function(sets, q) {
  ever <- integer(0); selected <- integer(0)
  for (nz in sets) {
    if (length(union(ever, nz)) > q) break
    ever <- union(ever, nz); selected <- nz
  }
  sort(selected)
}

# Exact lasso path by LARS with the lasso step; the non-zero set at every
# breakpoint, until more than q variables have entered.
lars_sets <- function(Z, y, q) {
  n <- nrow(Z); p <- ncol(Z)
  r <- y - mean(y)
  beta <- rep(0, p)
  cvec <- drop(crossprod(Z, r))
  C <- max(abs(cvec))
  active <- which.max(abs(cvec))
  sets <- list(integer(0)); ever <- integer(0)
  repeat {
    s <- sign(cvec[active])
    XA <- sweep(Z[, active, drop = FALSE], 2, s, "*")
    Ginv1 <- solve(crossprod(XA), rep(1, length(active)))
    AA <- 1 / sqrt(sum(Ginv1))
    w <- AA * Ginv1
    u <- drop(XA %*% w)
    a <- drop(crossprod(Z, u))
    gam <- C / AA; jnew <- NA
    for (k in setdiff(which(colSums(Z^2) > 0), active)) {
      for (cand in c((C - cvec[k]) / (AA - a[k]), (C + cvec[k]) / (AA + a[k]))) {
        if (is.finite(cand) && cand > 1e-12 && cand < gam) { gam <- cand; jnew <- k }
      }
    }
    d <- s * w
    gt <- -beta[active] / d
    jdrop <- NA
    pos <- which(gt > 1e-12)
    if (length(pos)) {
      m <- pos[which.min(gt[pos])]
      if (gt[m] < gam) { gam <- gt[m]; jdrop <- m; jnew <- NA }
    }
    beta[active] <- beta[active] + gam * d
    r <- r - gam * u
    C <- C - gam * AA
    if (!is.na(jdrop)) beta[active[jdrop]] <- 0
    nz <- which(beta != 0)
    sets <- c(sets, list(nz))
    ever <- union(ever, nz)
    if (length(ever) > q) break
    if (!is.na(jdrop)) active <- active[-jdrop]
    else if (!is.na(jnew)) active <- c(active, jnew)
    else break
    if (length(active) == 0) break
    cvec <- drop(crossprod(Z, r))
  }
  sets
}

# Weighted lasso on a working residual, intercept unpenalized.
wlasso <- function(A, r, w, b0, b, lambda, n, tol) {
  for (inner in 1:100000) {
    d0 <- sum(w * r) / sum(w); b0 <- b0 + d0; r <- r - d0
    moved <- abs(d0)
    for (j in seq_len(ncol(A))) {
      cj <- sum(w * A[, j]^2) / n
      if (cj == 0) next
      rho <- sum(w * A[, j] * r) / n + cj * b[j]
      new <- sign(rho) * max(abs(rho) - lambda, 0) / cj
      if (new != b[j]) { r <- r - A[, j] * (new - b[j]); moved <- max(moved, abs(new - b[j])); b[j] <- new }
    }
    if (moved < tol) break
  }
  list(b0 = b0, b = b)
}

probs <- function(Eta, K) {
  if (K == 2) return(cbind(1 - plogis(Eta[, 2]), plogis(Eta[, 2])))
  E <- exp(Eta - apply(Eta, 1, max)); E / rowSums(E)
}

# One penalty, warm-started: binomial (one vector) or symmetric multinomial.
l1_solve <- function(A, Y, K, lambda, B, b0, tol = 1e-13, maxit = 10000) {
  n <- nrow(A); free <- if (K == 2) 2 else seq_len(K)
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
  G <- crossprod(A, P - Y) / n
  kkt <- ifelse(B != 0, abs(G + lambda * sign(B)), pmax(abs(G) - lambda, 0))[, free, drop = FALSE]
  list(B = B, b0 = b0, kkt = max(kkt, abs(colMeans(P - Y))[free]))
}

logistic_sets <- function(Z, y, q) {
  n <- nrow(Z); cls <- sort(unique(y)); K <- length(cls)
  Y <- sapply(cls, function(k) as.numeric(y == k))
  free <- if (K == 2) 2 else seq_len(K)
  Yf <- Y[, free, drop = FALSE]
  lam_max <- max(abs(crossprod(Z, sweep(Yf, 2, colMeans(Yf))))) / n
  B <- matrix(0, ncol(Z), K)
  b0 <- if (K == 2) c(0, qlogis(mean(Y[, 2]))) else log(colMeans(Y))
  sets <- list(); ever <- integer(0); worst <- 0
  for (k in 1:150) {
    fit <- l1_solve(Z, Y, K, lam_max * 10^(-k / 50), B, b0)
    B <- fit$B; b0 <- fit$b0; worst <- max(worst, fit$kkt)
    nz <- which(apply(B[, free, drop = FALSE] != 0, 1, any))
    sets <- c(sets, list(nz))
    ever <- union(ever, nz)
    if (length(ever) > q) break
  }
  attr(sets, "kkt") <- worst
  sets
}

# ── data and the app's subsamples ───────────────────────────────────────────
frac <- function(v) v - floor(v)
i <- 0:59
primes <- c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)
X <- sapply(seq_along(primes), function(k) frac(i * sqrt(primes[k]) + 0.1 * k))
u <- frac(i * 0.8191725133961645 + 0.6)
s <- 3 * (X[, 1] - 0.5) - 2.5 * (X[, 2] - 0.5) + 2 * (X[, 3] - 0.5)
outcomes <- list(
  numeric = s + 4 * (u - 0.5),
  `two-class` = as.numeric(u < plogis(4 * s)),
  `three-class` = ifelse(s + (u - 0.5) < -0.3, 0, ifelse(s + (u - 0.5) < 0.3, 1, 2))
)
S <- as.matrix(read.csv(file.path(here, "fixtures", "stability_subsamples.csv"))) + 1
par <- stabsel_parameters(ncol(X), cutoff = 0.75, PFER = 1)

for (nm in names(outcomes)) {
  y <- outcomes[[nm]]
  worst <- 0
  sel <- lapply(seq_len(nrow(S)), function(b) {
    rows <- S[b, ]
    Z <- standardize(X[rows, ])
    sets <- if (nm == "numeric") lars_sets(Z, y[rows], par$q) else logistic_sets(Z, y[rows], par$q)
    if (!is.null(attr(sets, "kkt"))) worst <<- max(worst, attr(sets, "kkt"))
    first_q(sets, par$q)
  })
  mask <- vapply(sel, function(v) sum(2^(v - 1)), 0)
  counts <- tabulate(unlist(sel), nbins = ncol(X))
  if (nm != "numeric") show(paste(nm, "largest KKT violation"), worst)
  show(paste(nm, "selection counts"), counts)
  show(paste(nm, "stable set (count >= 75)"), which(counts / nrow(S) >= par$cutoff))
  show(paste(nm, "subsample bitmasks"), mask)
}
cat(R.version.string, "\n")
