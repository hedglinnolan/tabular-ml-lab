# Reference values for the Wilcoxon signed-rank and rank-sum (Mann-Whitney)
# tests in ml/stats_tests.py: R 4.6.0's wilcox.test with its defaults
# (exact = NULL, correct = TRUE).
#
# R 4.6.0's rules, read from stats:::wilcox.test.default and its helpers:
#   signed rank: exact when n < 50, n counting zero differences; with ties or
#     zeros the exact distribution is conditional on the observed ranks (zeros
#     are ranked with the rest and then dropped from the permutation); the
#     normal approximation drops zeros, corrects the variance for ties and
#     applies the continuity correction. Statistic V.
#   rank sum: exact when both samples have fewer than 50 observations,
#     conditional on the tied ranks when there are ties; otherwise the normal
#     approximation with tie-corrected variance and continuity correction.
#     Statistic W = sum of the first sample's ranks - n1 (n1 + 1) / 2.
#
# Base R only. Run with:
#   Rscript --vanilla tests/r/wilcoxon_reference.R
#
# The data are built from integer arithmetic so R and Python construct the
# same numbers; tests/test_wilcoxon_tests_match_r_4_6.py builds them the same
# way and pins every line this prints.

cat(R.version.string, "\n")

seq_mod <- function(n, a, m, off, scale = 1) (((seq_len(n) * a) %% m) + off) / scale

one <- function(name, d) {
  for (alt in c("two.sided", "less", "greater")) {
    r <- suppressWarnings(wilcox.test(d, alternative = alt))
    cat(sprintf("signed|%s|%s|%.17g|%.17g|%s\n", name, alt, r$statistic, r$p.value, r$method))
  }
}

two <- function(name, x, y) {
  for (alt in c("two.sided", "less", "greater")) {
    r <- suppressWarnings(wilcox.test(x, y, alternative = alt))
    cat(sprintf("ranksum|%s|%s|%.17g|%.17g|%s\n", name, alt, r$statistic, r$p.value, r$method))
  }
}

# ── signed rank ───────────────────────────────────────────────────────────
x <- c(1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30)
y <- c(0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29)
one("depression_n9", x - y)                       # ?wilcox.test, no ties
r <- wilcox.test(x, y, paired = TRUE)             # the paired call is the same test
cat(sprintf("paired_check|%.17g|%.17g\n", r$statistic, r$p.value))
one("ties_n10", c(1, 2, 2, 3, -1, 4, 5, 5, -2, 6))
one("zeros_n10", c(0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9))
one("distinct_n49", seq_mod(49, 37, 101, -30.25))  # exact, no ties
one("distinct_n50", seq_mod(50, 37, 101, -30.25))  # n = 50: normal approximation
one("ties_n49", seq_mod(49, 37, 11, -4.5))         # exact, conditional on ties
one("tieszeros_n49", seq_mod(49, 37, 11, -4))      # exact, ties and zeros
one("zeros_n52_47_nonzero", c(0, 0, 0, 0, 0, seq_mod(47, 37, 101, -30.25)))  # n counts zeros: normal
one("tieszeros_n60", seq_mod(60, 37, 11, -4))      # normal, ties and zeros

# ── rank sum ──────────────────────────────────────────────────────────────
two("example_10_5", c(0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46),
    c(1.15, 0.88, 0.90, 0.74, 1.21))              # ?wilcox.test, no ties
two("ties_6_7", c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8))
two("distinct_49_49", seq_mod(49, 37, 101, 0.25), seq_mod(49, 53, 103, 0.5))
two("ties_49_49", seq_mod(49, 37, 13, 0), seq_mod(49, 53, 13, 1))
two("distinct_50_30", seq_mod(50, 37, 101, 0.25), seq_mod(30, 53, 103, 0.5))
two("ties_10_60", seq_mod(10, 37, 13, 0), seq_mod(60, 53, 13, 1))
