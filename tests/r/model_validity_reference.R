# Validity checks of feat/the-train-page-separates-performance-from-validity
# (K7): ml/model_validity.py residual_pattern, spread_vs_fitted, residual_qq,
# cooks_distance, fold_stability (its observed part), events_per_parameter and
# overfitting_gap. calibration_fit is checked by K7's own
# tests/r/calibration_reference.R.
#
# WHAT IT CHECKS.
#   residual_pattern: the R^2 of the residual on a cubic in the standardized
#     prediction (z uses the SD with divisor n), its overall F test, and the
#     R^2 of the straight-line part.
#   spread_vs_fitted: Spearman's rho between |residual| and the prediction.
#   residual_qq: sample skewness G1 and excess kurtosis G2 (the bias-adjusted
#     estimators), and the Q-Q points: sorted standardized residuals against
#     qnorm((i - 0.5) / n).
#   cooks_distance: Cook's distance of the least-squares fit with intercept,
#     and the cut-off, the median of F(k, n - k).
#   fold_stability: the per-fold RMSE and their sample SD. (The expected SD
#     comes from 200 random subsets drawn with NumPy's generator, which R
#     cannot reproduce; it is not checked.)
#   events_per_parameter: rarer-class count / number of columns.
#   overfitting_gap: training score minus unseen score.
#
# R DEFINITION. Base R: lm with summary()$r.squared and $fstatistic, pf, cor
# (method = "spearman"), cooks.distance, qf, qnorm, sd. G1 and G2 written out
# as Joanes & Gill (1998) define them, the type-2 estimators of
# e1071::skewness and e1071::kurtosis (e1071 is not installed).
#
# PYTHON PIN. tests/test_model_validity_matches_r.py on this branch; it runs
# once ml/model_validity.py exists (K7 merged) and is skipped before.
#
# Run: Rscript --vanilla tests/r/model_validity_reference.R

show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:29
x <- 4 * frac(i * 0.6180339887498949 + 0.1) - 2
y <- 1 + x + 0.6 * x^2 + (frac(i * 0.8191725133961645 + 0.4) - 0.5)
yhat <- 1.2 + 1.0 * x
r <- y - yhat
n <- length(y)

z <- (yhat - mean(yhat)) / sqrt(mean((yhat - mean(yhat))^2))
cub <- summary(lm(r ~ z + I(z^2) + I(z^3)))
f <- cub$fstatistic
show("pattern: cubic R^2", cub$r.squared)
show("pattern: F p-value", pf(f[1], f[2], f[3], lower.tail = FALSE))
show("pattern: straight-line R^2", summary(lm(r ~ z))$r.squared)

show("spread: Spearman rho", cor(abs(r), yhat, method = "spearman"))

m2 <- mean((r - mean(r))^2); m3 <- mean((r - mean(r))^3); m4 <- mean((r - mean(r))^4)
g1 <- m3 / m2^1.5; g2 <- m4 / m2^2 - 3
G1 <- g1 * sqrt(n * (n - 1)) / (n - 2)
G2 <- ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
show("qq: skewness G1", G1)
show("qq: excess kurtosis G2", G2)
show("qq: theoretical (first, last)", qnorm((c(1, n) - 0.5) / n))
show("qq: sample (first, last)", range((r - mean(r)) / sd(r)))

x2 <- 3 * frac(i * 0.7548776662466927 + 0.3)
yc <- 2 + 1.5 * x - 0.8 * x2 + (frac(i * 0.5698402909980532 + 0.2) - 0.5)
yc[30] <- yc[30] + 6                     # one influential row
fit <- lm(yc ~ x + x2)
k <- length(coef(fit))
show("cook: values", cooks.distance(fit))
show("cook: max", max(cooks.distance(fit)))
show("cook: cut-off qf(0.5, k, n - k)", qf(0.5, k, n - k))

fold <- i %% 5
rm <- vapply(0:4, function(f) sqrt(mean(r[fold == f]^2)), 0)
show("stability: per-fold RMSE", rm)
show("stability: observed SD", sd(rm))

ycls <- c(rep(1, 7), rep(0, 23))
show("events per parameter, 4 columns", min(table(ycls)) / 4)
show("overfitting gap 0.91 - 0.78", 0.91 - 0.78)
cat(R.version.string, "\n")
