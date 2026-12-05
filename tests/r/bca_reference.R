# BCa bootstrap interval: ml/bootstrap.py (_bca_constants, _bca_ci, bootstrap_metric).
#
# WHAT IT CHECKS. The bias correction z0, the acceleration a, and the 95% BCa
# interval of the RMSE, given the same 1,000 bootstrap replicates the app draws
# (seed 42) and the full leave-one-out jackknife.
#
# R DEFINITION. Efron & Tibshirani (1993), An Introduction to the Bootstrap,
# ch. 14 (eqs. 14.14 and 14.15), written out in base R:
#   z0  = qnorm(share of replicates below the estimate)
#   a   = sum(d^3) / (6 * sum(d^2)^1.5),  d = mean(jackknife) - jackknife
#   adj = pnorm(z0 + (z0 + z) / (1 - a * (z0 + z)))
#   CI  = quantile(t, adj, type = 7)        (linear interpolation, as np.percentile)
# and, for comparison, boot::boot.ci(type = "bca") from the recommended package
# boot (Canty & Ripley; Davison & Hinkley 1997, sec. 5.3.2) with the empirical
# influence values L = (n - 1) * (mean(jack) - jack). boot.ci computes the same
# z0 and a, then reads the endpoints with boot:::norm.inter, which interpolates
# on the normal-quantile scale between the (R + 1) * alpha order statistics
# instead of linearly between the 1 + (R - 1) * alpha order statistics. That
# moves the endpoints a little; both readings are printed below.
#
# DATA. tests/r/fixtures/bca_sample.csv (y_true, y_pred) and
# tests/r/fixtures/bca_replicates.csv (the replicates, in the app's draw order),
# written by tests/r/fixtures/write_fixtures.py.
#
# PYTHON PIN. tests/test_bca_uses_the_full_jackknife.py on branch
# fix/bca-uses-the-full-jackknife (R_T0, R_Z0, R_A_FULL, R_CI, tolerance 1e-9).
# main still caps the jackknife at the first 200 rows; the values printed under
# "first-200 cap" are what main computes.
#
# Run: Rscript --vanilla tests/r/bca_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

d <- read.csv(file.path(here, "fixtures", "bca_sample.csv"))
t <- read.csv(file.path(here, "fixtures", "bca_replicates.csv"))$t
rmse <- function(a, b) sqrt(mean((a - b)^2))
n <- nrow(d)
R <- length(t)

t0 <- rmse(d$y_true, d$y_pred)
jack <- vapply(seq_len(n), function(i) rmse(d$y_true[-i], d$y_pred[-i]), 0)

bca <- function(t0, t, jack, alpha = 0.05) {
  dd <- mean(jack) - jack
  a <- sum(dd^3) / (6 * sum(dd^2)^1.5)
  z0 <- qnorm(mean(t < t0))
  z <- qnorm(c(alpha / 2, 1 - alpha / 2))
  adj <- pnorm(z0 + (z0 + z) / (1 - a * (z0 + z)))
  adj <- pmin(pmax(adj, 0.001), 0.999)   # the app's clamp; inactive here
  list(z0 = z0, a = a, adj = adj, ci = quantile(t, adj, type = 7, names = FALSE))
}

full <- bca(t0, t, jack)
show("n, R", c(n, R))
show("estimate (RMSE)", t0)
show("z0", full$z0)
show("acceleration a (full jackknife)", full$a)
show("adjusted percentiles", full$adj)
show("BCa 95% CI, type 7", full$ci)

# What main computes: jackknife values past row 200 replaced by the mean of
# the first 200.
jack_cap <- c(jack[1:200], rep(mean(jack[1:200]), n - 200))
cap <- bca(t0, t, jack_cap)
show("acceleration a (first-200 cap)", cap$a)
show("BCa 95% CI (first-200 cap)", cap$ci)
show("ratio a_cap / a_full", cap$a / full$a)

# boot::boot.ci on the same replicates and influence values.
suppressPackageStartupMessages(library(boot))
b <- boot(d, function(dat, i) rmse(dat$y_true[i], dat$y_pred[i]), R = 2)
b$t <- matrix(t, ncol = 1)
b$t0 <- t0
b$R <- R
L <- (n - 1) * (mean(jack) - jack)
bc <- boot.ci(b, conf = 0.95, type = "bca", L = L)
show("boot.ci a from L", sum(L^3) / (6 * sum(L^2)^1.5))
show("boot.ci BCa 95% CI (norm.inter)", bc$bca[4:5])
show("norm.inter at the same adj", boot:::norm.inter(t, full$adj)[, 2])
show("order-stat position, boot.ci", (R + 1) * full$adj)
show("order-stat position, type 7", 1 + (R - 1) * full$adj)
cat(R.version.string, "\n")
