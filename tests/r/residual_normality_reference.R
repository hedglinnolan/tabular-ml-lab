# Residual normality: ml/eda_actions.py normality_residuals.
#
# WHAT IT CHECKS. The Shapiro-Wilk W and p-value of the residuals of the OLS
# fit of the target on the numeric features, with each feature's missing values
# filled with its median over all rows and rows with a missing target dropped,
# as the app does.
#
# R DEFINITION. Base R stats::shapiro.test (Royston 1995, algorithm AS R94) on
# residuals(stats::lm(...)).
#
# PYTHON PIN. tests/test_eda_diagnostics_match_r.py on this branch, against
# main (no fix branch changes this function).
#
# Run: Rscript --vanilla tests/r/residual_normality_reference.R

show <- function(name, x) cat(sprintf("%-24s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:29
x1 <- 10 * frac(i * 0.6180339887498949 + 0.1)
x2 <- 5 * frac(i * 0.7548776662466927 + 0.3)
x4 <- 8 * frac(i * 0.4142135623730951 + 0.05)
y <- 2 + 0.5 * x1 - 0.3 * x2 + 0.2 * x4 + 2 * (frac(i * 0.8191725133961645 + 0.4) - 0.5)
x1[c(4, 18)] <- NA     # rows 3 and 17 counting from 0
x4[9] <- NA            # row 8
y[26] <- NA            # row 25
fill <- function(v) { v[is.na(v)] <- median(v, na.rm = TRUE); v }
d <- data.frame(x1 = fill(x1), x2 = x2, x4 = fill(x4), y = y)
d <- d[!is.na(d$y), ]
r <- residuals(lm(y ~ x1 + x2 + x4, data = d))
sw <- shapiro.test(r)
show("n residuals", length(r))
show("Shapiro-Wilk W, p", c(sw$statistic, sw$p.value))
cat(R.version.string, "\n")
