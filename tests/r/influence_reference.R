# Leverage and Cook's distance: ml/eda_actions.py influence_diagnostics.
#
# WHAT IT CHECKS. Every hat value and every Cook's distance of the OLS fit of
# the target on the numeric features, the maximum of each, the 2k/n leverage
# cut-off and the counts above it and above Cook's D = 1.
#
# R DEFINITION. stats::hatvalues and stats::cooks.distance on stats::lm (base
# R). cooks.distance follows Cook (1977): D_i = e_i^2 / (k * s^2) * h_i / (1 - h_i)^2
# with s^2 = SSE / (n - k) and k the number of coefficients.
#
# PYTHON PINS.
#   leverage (unchanged on every branch): tests/test_eda_diagnostics_match_r.py
#     on this branch, against main's influence_diagnostics.
#   Cook's distance: tests/test_cooks_distance_matches_r.py on branch
#     fix/cooks-distance-matches-r (R_COOKS, rtol 1e-9). main divides SSE by n,
#     which inflates every value by n / (n - k): the last line below.
#
# Run: Rscript --vanilla tests/r/influence_reference.R

show <- function(name, x) cat(sprintf("%-30s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

x1 <- c(1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.5, 15.0)
x2 <- c(3.3, 1.9, 4.4, 2.8, 5.1, 3.7, 6.2, 4.0, 5.5, 7.1, 6.6, 2.0)
y <- c(5.1, 6.0, 8.2, 9.1, 11.3, 11.9, 15.2, 14.8, 17.9, 20.4, 21.7, 35.0)
fit <- lm(y ~ x1 + x2)
h <- hatvalues(fit)
cd <- cooks.distance(fit)
n <- length(y)
k <- length(coef(fit))
show("hat values", h)
show("max leverage", max(h))
show("2k/n cut-off", 2 * k / n)
show("n above 2k/n", sum(h > 2 * k / n))
show("Cook's distance", cd)
show("max Cook's distance", max(cd))
show("n with Cook's D > 1", sum(cd > 1))
show("main's values (SSE/n) = cd * n/(n-k)", cd * n / (n - k))
cat(R.version.string, "\n")
