# Importance rank agreement: ml/eval.py compare_importance_ranks.
#
# WHAT IT CHECKS. For two models' permutation importances over the same
# features: Spearman's rho (mid-ranks for ties), its two-sided p-value, and
# how many of the top-k features the two share.
#
# R DEFINITION. Base R stats::cor.test(method = "spearman", exact = FALSE): rho
# is the Pearson correlation of the mid-ranks, and the p-value is the t
# approximation, t = rho sqrt((n - 2) / (1 - rho^2)) on n - 2 df, which is what
# SciPy's spearmanr computes. cor.test's DEFAULT for n < 1290 without ties is
# the exact null distribution (algorithm AS 89), a different p-value; both are
# printed for an untied pair. Top-k: order(decreasing = TRUE).
#
# NOTE. compare_importance_ranks is called by no page on main (only by
# scripts/smoke_check.py); its p-value is not displayed anywhere.
#
# PYTHON PIN. tests/test_importance_and_multiplicity_match_r.py on this branch,
# against main (no fix branch changes this function).
#
# Run: Rscript --vanilla tests/r/importance_rank_reference.R

show <- function(name, x) cat(sprintf("%-36s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

a <- c(0.120, 0.045, 0.300, 0.010, 0.045, 0.200, 0.002, 0.080)
b <- c(0.100, 0.060, 0.250, 0.030, 0.020, 0.150, 0.005, 0.110)
ct <- suppressWarnings(cor.test(a, b, method = "spearman", exact = FALSE))
show("rho (a has a tie)", ct$estimate)
show("p, t approximation", ct$p.value)
top <- function(v, k) order(v, decreasing = TRUE)[1:k]
show("top-3 overlap", length(intersect(top(a, 3), top(b, 3))))

c2 <- c(0.110, 0.045, 0.300, 0.010, 0.050, 0.200, 0.002, 0.080)
ct2 <- cor.test(c2, b, method = "spearman", exact = FALSE)
show("untied: rho", ct2$estimate)
show("untied: p, t approximation", ct2$p.value)
show("untied: p, cor.test default (exact)", cor.test(c2, b, method = "spearman")$p.value)
cat(R.version.string, "\n")
