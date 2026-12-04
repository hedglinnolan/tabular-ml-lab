# Hypothesis tests recomputed in base R: ml/stats_tests.py
# k_sample_location_test (Kruskal-Wallis), categorical_association_test
# (chi-square, Fisher's exact test) and normality_check (Shapiro-Wilk), and
# fisher_conditional_or on fix/wilcoxon-and-fisher-follow-r.
#
# WHAT IT CHECKS.
#   Kruskal-Wallis H (tie-corrected) and p.
#   Chi-square on a 2x2 table WITH Yates' continuity correction (what the app
#   runs on a 2x2 table when Fisher's test is not chosen), and on a 2x3 table,
#   where no correction applies.
#   Fisher's exact test on 2x2 tables: the two-sided p-value, and the
#   conditional maximum-likelihood odds ratio with its 95% interval (the
#   estimate fisher.test reports; main reports the sample odds ratio ad/bc).
#   Shapiro-Wilk W and p.
#
# R DEFINITION. Base R stats::kruskal.test, stats::chisq.test (correct = TRUE
# is its default), stats::fisher.test, stats::shapiro.test. fisher.test finds
# the conditional MLE and interval with uniroot at its default tolerance, which
# is loose (its upper bound for [[3,1],[1,3]] is 621.93 against 626.24); the
# same roots are found here to 1e-13 from the noncentral hypergeometric
# distribution exactly as fisher.test's own code defines it (dnhyper, mnhyper,
# pnhyper in the stats sources).
#
# PYTHON PINS.
#   tests/test_hypothesis_tests_match_r.py on this branch, against main:
#     Kruskal-Wallis, both chi-square tests, the Fisher p-values, Shapiro-Wilk.
#   tests/test_wilcoxon_and_fisher_follow_r.py on fix/wilcoxon-and-fisher-
#     follow-r: the conditional MLE and interval (the TIGHT values, rel 1e-8).
#
# WILCOXON NOTE (not pinned; the owner is choosing which R convention to
# follow). The last block prints, for one tied sample, what R 4.6.0's
# wilcox.test returns by default (exact conditional inference with ties, new in
# R 4.6.0) and with exact = FALSE (R 4.0-4.5's rule for ties, which the branch
# implements).
#
# Run: Rscript --vanilla tests/r/hypothesis_tests_reference.R

show <- function(name, x) cat(sprintf("%-40s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

# Kruskal-Wallis, with ties across groups.
g1 <- c(2.1, 3.4, 2.8, 3.4, 1.9, 2.5)
g2 <- c(3.9, 4.4, 3.4, 5.0, 4.1)
g3 <- c(2.8, 3.1, 2.2, 2.5, 3.0, 2.9, 3.6)
kw <- kruskal.test(list(g1, g2, g3))
show("Kruskal-Wallis H, p", c(kw$statistic, kw$p.value))

# Chi-square.
m22 <- matrix(c(18, 7, 9, 16), 2, byrow = TRUE)
c22 <- chisq.test(m22)
show("2x2 chi-square with Yates X2, p", c(c22$statistic, c22$p.value))
c22u <- chisq.test(m22, correct = FALSE)
show("2x2 without Yates X2, p (not used)", c(c22u$statistic, c22u$p.value))
m23 <- matrix(c(12, 9, 4, 6, 10, 14), 2, byrow = TRUE)
c23 <- chisq.test(m23)
show("2x3 chi-square X2, p", c(c23$statistic, c23$p.value))

# Fisher's exact test.
cond_or <- function(x, conf = 0.95, tol = 1e-13) {
  m <- sum(x[, 1]); n <- sum(x[, 2]); k <- sum(x[1, ]); x <- x[1, 1]
  lo <- max(0, k - n); hi <- min(k, m)
  support <- lo:hi
  logdc <- dhyper(support, m, n, k, log = TRUE)
  dnhyper <- function(ncp) { d <- logdc + log(ncp) * support; d <- exp(d - max(d)); d / sum(d) }
  mnhyper <- function(ncp) {
    if (ncp == 0) return(lo); if (ncp == Inf) return(hi); sum(support * dnhyper(ncp))
  }
  pnhyper <- function(q, ncp, upper.tail = FALSE) {
    if (ncp == 1) return(if (upper.tail) phyper(x - 1, m, n, k, lower.tail = FALSE)
                         else phyper(x, m, n, k))
    if (ncp == 0) return(as.numeric(if (upper.tail) q <= lo else q >= lo))
    if (ncp == Inf) return(as.numeric(if (upper.tail) q <= hi else q >= hi))
    sum(dnhyper(ncp)[if (upper.tail) support >= q else support <= q])
  }
  root <- function(f, int) uniroot(f, int, tol = tol)$root
  mle <- if (x == lo) 0 else if (x == hi) Inf else {
    mu <- mnhyper(1)
    if (mu > x) root(function(t) mnhyper(t) - x, c(0, 1))
    else if (mu < x) 1 / root(function(t) mnhyper(1 / t) - x, c(.Machine$double.eps, 1))
    else 1
  }
  alpha <- (1 - conf) / 2
  ncp.U <- function(x, alpha) {
    if (x == hi) return(Inf)
    p <- pnhyper(x, 1)
    if (p < alpha) root(function(t) pnhyper(x, t) - alpha, c(0, 1))
    else if (p > alpha) 1 / root(function(t) pnhyper(x, 1 / t) - alpha, c(.Machine$double.eps, 1))
    else 1
  }
  ncp.L <- function(x, alpha) {
    if (x == lo) return(0)
    p <- pnhyper(x, 1, upper.tail = TRUE)
    if (p > alpha) root(function(t) pnhyper(x, t, upper.tail = TRUE) - alpha, c(0, 1))
    else if (p < alpha) 1 / root(function(t) pnhyper(x, 1 / t, upper.tail = TRUE) - alpha,
                                 c(.Machine$double.eps, 1))
    else 1
  }
  c(mle, ncp.L(x, alpha), ncp.U(x, alpha))
}
for (cells in list(c(3, 1, 1, 3), c(8, 2, 1, 5), c(5, 0, 2, 6), c(12, 5, 4, 14))) {
  tab <- matrix(cells, 2, byrow = TRUE)
  ft <- fisher.test(tab)
  tag <- paste0("[[", cells[1], ",", cells[2], "],[", cells[3], ",", cells[4], "]]")
  show(paste(tag, "fisher.test p"), ft$p.value)
  show(paste(tag, "fisher.test estimate, CI"), c(ft$estimate, ft$conf.int))
  show(paste(tag, "conditional MLE, CI (tight)"), cond_or(tab))
  show(paste(tag, "sample OR ad/bc (main)"), (cells[1] * cells[4]) / (cells[2] * cells[3]))
}

# Shapiro-Wilk.
x <- c(4.2, 5.1, 3.9, 6.3, 5.5, 4.8, 7.9, 5.0, 4.4, 6.1, 5.7, 9.8, 4.6, 5.2, 6.8)
sw <- shapiro.test(x)
show("Shapiro-Wilk W, p", c(sw$statistic, sw$p.value))

# Wilcoxon signed-rank on a tied sample (note only).
d <- c(1, 2, 2, 3, -1, 4, 5, 5, -2, 6)
w_def <- wilcox.test(d)
w_old <- wilcox.test(d, exact = FALSE, correct = TRUE)
show("Wilcoxon ties: R 4.6.0 default V, p", c(w_def$statistic, w_def$p.value))
show("Wilcoxon ties: exact = FALSE V, p", c(w_old$statistic, w_old$p.value))
show("Wilcoxon ties: exact = FALSE, correct = FALSE p",
     wilcox.test(d, exact = FALSE, correct = FALSE)$p.value)
cat(R.version.string, "\n")
