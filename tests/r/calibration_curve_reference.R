# Calibration curve, Brier score, ECE, MCE and the C-statistic:
# ml/calibration.py calibration_classification and c_statistic.
#
# WHAT IT CHECKS.
#   Reliability bins: 10 equal-width bins on [0, 1], each [k/10, (k+1)/10)
#   except the last, [0.9, 1]; per bin the count, the mean predicted risk and
#   the observed share of events. A risk within 1e-9 below an edge counts as on
#   it: bin = min(floor((p + 1e-9) * 10), 9) + 1. The edges used to be
#   seq(0, 1, length.out = 11), whose 0.30000000000000004, 0.60000000000000009
#   and 0.70000000000000007 put risks of exactly 0.3, 0.6 and 0.7 in the bin
#   below, in R's cut() as in the app; the script prints both.
#   Brier score: mean((p - y)^2).
#   ECE: sum over non-empty bins of (n_b / n) * |observed_b - predicted_b|;
#   MCE: the largest of those absolute gaps.
#   C-statistic: the concordance probability, ties counted one half.
#
# R DEFINITION.
#   Brier: Brier (1950), Mon Weather Rev 78:1-3; the "Brier" that rms::val.prob
#     reports is mean((p - y)^2). rms is not installed.
#   Bins, ECE, MCE: Naeini, Cooper & Hauskrecht (2015, AAAI) and Guo et al.
#     (2017, ICML) definitions, written with floor() and tapply.
#   C-statistic: the Mann-Whitney identity (Hanley & McNeil 1982, Radiology
#     143:29-36), (sum of the events' mid-ranks - n1 (n1 + 1) / 2) / (n1 n0),
#     which is the AUC pROC::auc reports; pROC is not installed. Checked two
#     more ways: by counting concordant pairs, and from wilcox.test's W.
#
# PYTHON PIN. tests/test_calibration_curve_matches_r.py on this branch, against
# main (no fix branch changes these functions).
#
# Run: Rscript --vanilla tests/r/calibration_curve_reference.R

show <- function(name, x) cat(sprintf("%-28s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

p <- c(0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25,
       0.28, 0.30, 0.30, 0.33, 0.35, 0.38, 0.40, 0.42, 0.45, 0.50,
       0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72,
       0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.93, 0.97, 1.00)
y <- c(0, 0, 0, 0, 1, 0, 0, 0, 1, 0,
       0, 1, 0, 0, 0, 1, 0, 1, 0, 1,
       0, 1, 0, 1, 1, 0, 1, 1, 0, 1,
       1, 1, 0, 1, 1, 1, 1, 1, 0, 1)
n <- length(y)

show("Brier", mean((p - y)^2))

edges <- seq(0, 1, length.out = 11)
show("seq() edges 4, 7, 8", edges[c(4, 7, 8)])
old_bin <- cut(p, edges, right = FALSE, include.lowest = TRUE, labels = FALSE)
show("cut() bin counts (old)", tabulate(old_bin, nbins = 10))
reliability_bin <- function(p) pmin(floor((p + 1e-9) * 10), 9) + 1
typical <- c(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 3/10, 6/10, 7/10)
show("typical risks", typical)
show("their bins", reliability_bin(typical))
show("their cut() bins (old)", cut(typical, edges, right = FALSE, include.lowest = TRUE,
                                   labels = FALSE))
bin <- reliability_bin(p)
counts <- tabulate(bin, nbins = 10)
obs <- pred <- rep(0, 10)
obs[sort(unique(bin))] <- tapply(y, bin, mean)
pred[sort(unique(bin))] <- tapply(p, bin, mean)
show("bin counts", counts)
show("bin observed share", obs)
show("bin mean predicted", pred)
ne <- counts > 0
gap <- abs(obs[ne] - pred[ne])
show("ECE", sum(counts[ne] / sum(counts) * gap))
show("MCE", max(gap))

n1 <- sum(y == 1); n0 <- sum(y == 0)
r <- rank(p)
show("C (Mann-Whitney)", (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0))
conc <- outer(p[y == 1], p[y == 0], function(a, b) (a > b) + 0.5 * (a == b))
show("C (pair count)", mean(conc))
show("C (wilcox.test W / n1 n0)",
     suppressWarnings(wilcox.test(p[y == 1], p[y == 0], exact = FALSE))$statistic / (n1 * n0))
cat(R.version.string, "\n")
