# Reference values for the high-leverage rule in ml/eda_actions.py
# (influence_diagnostics) and the rule the Theory Reference page states.
#
# The rule is h_ii > 2k/n, where k is the number of fitted coefficients
# (the features plus the intercept) and n the number of observations. In R,
# k = length(coef(fit)) for lm(y ~ x1 + x2), which is 3, not 2.
#
# Base R only (stats::lm). Run with:
#   Rscript --vanilla tests/r/leverage_rule_reference.R
#
# tests/test_the_leverage_rule_says_k.py uses the same 12 rows as
# tests/test_cooks_distance_matches_r.py and pins the numbers this prints.

x1 <- c(1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.5, 15.0)
x2 <- c(3.3, 1.9, 4.4, 2.8, 5.1, 3.7, 6.2, 4.0, 5.5, 7.1, 6.6, 2.0)
y  <- c(5.1, 6.0, 8.2, 9.1, 11.3, 11.9, 15.2, 14.8, 17.9, 20.4, 21.7, 35.0)

fit <- lm(y ~ x1 + x2)
h <- hatvalues(fit)
k <- length(coef(fit))
n <- nobs(fit)

cat(sprintf("k=%d n=%d\n", k, n))
cat(sprintf("mean_leverage=%.15f (k/n=%.15f)\n", mean(h), k / n))
cat(sprintf("threshold_2k_over_n=%.15f\n", 2 * k / n))
cat(sprintf("n_above_2k_over_n=%d\n", sum(h > 2 * k / n)))
cat(sprintf("threshold_2p_over_n=%.15f n_above_2p_over_n=%d\n",
            2 * (k - 1) / n, sum(h > 2 * (k - 1) / n)))
cat("hatvalues:", sprintf("%.15f", h), "\n")
