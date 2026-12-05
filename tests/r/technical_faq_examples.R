# Technical FAQ worked examples, reproduced in R.
#
# WRITTEN BY scripts/export_verification_table.py FROM ml/technical_faq; do not
# edit it directly. Each block is the R code shown under one worked example on the
# Theory Reference page. Run with R 4.6.0 (base R and recommended packages):
#
#   Rscript --vanilla tests/r/technical_faq_examples.R
#
# Every printed line is "anchor<TAB>name<TAB>value" with 17 significant
# digits. `scripts/export_verification_table.py --pin <output>` writes them to
# ml/technical_faq/r_values.json, which tests/test_the_technical_faq_examples_agree.py
# holds the app's live output to.

.faq_print <- function(anchor, v) {
  for (n in names(v)) cat(anchor, "\t", n, "\t", formatC(v[[n]], digits = 17, format = "g"), "\n", sep = "")
}
cat("R_VERSION\t", paste(R.version$major, R.version$minor, sep = "."), "\n", sep = "")

# Hard limits: where each comes from
.faq_print('hard-limits-where-each-comes-from', local({
  x <- c(90, 5, 110, 2000, 130, 95, 102, 88)
  c(floor = 10, ceiling = 1456, n_outside = sum(x < 10 | x > 1456), n_present = length(x))
}))

# The plausibility band (NHANES p01–p99) and its presets
.faq_print('plausibility-band', local({
  x <- c(60, 70, 80, 90, 100); w <- c(0.5, 29.5, 40, 29.5, 0.5); F <- cumsum(w) / sum(w)
  c(p01 = x[which(F >= 0.01)[1]], p99 = x[which(F >= 0.99)[1]], flag_sensitive = as.numeric(1/25 > 0.03), flag_standard = as.numeric(1/25 > 0.05), flag_lenient = as.numeric(1/25 > 0.10))
}))

# Data sufficiency rating
.faq_print('data-sufficiency', local({
  rate <- function(n, p, events = NA, params = NA) { l <- 4 - findInterval(n, c(50, 100, 500, 5000))
    if (p / n > 1) l <- max(l, 4) else if (p / n > 0.5) l <- max(l, 3)                  # the least favorable
    e <- events / params; if (!is.na(e)) { if (e < 5) l <- max(l, 4) else if (e < 10) l <- max(l, 3) }; l }
  c(`level 1` = rate(120, 15, 30, 18), `EPV 1` = 30 / 18, `level 2` = rate(1000, 600), `p/n 2` = 600 / 1000,
    `level 3` = rate(1000, 10, 300, 10))
}))

# The missingness screen and its Benjamini–Hochberg q-values
.faq_print('missingness-screen', local({
  y <- rep(1:0, each = 6); miss <- list(A = 1:4, B = 5:8, C = c(1:3, 7))
  p <- sapply(miss, function(i) fisher.test(table(seq_along(y) %in% i, y))$p.value); q <- p.adjust(p, 'BH')
  gap <- sapply(miss, function(i) abs(mean(y[i]) - mean(y[-i])))
  c(`p A` = p[['A']], `q A` = q[['A']], `gap A` = gap[['A']], `p B` = p[['B']], `q B` = q[['B']], `gap B` = gap[['B']], `p C` = p[['C']], `q C` = q[['C']], `gap C` = gap[['C']], n_significant = sum(q < 0.05))
}))

# Mutual information
.faq_print('mutual-information', local({
  x <- c(1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2); y <- rep(0:1, each = 8); n <- 16
  m <- sapply(1:n, function(i) { d <- sort(abs(x[i] - x[y == y[i] & seq_len(n) != i]))[3]; sum(abs(x[i] - x) < d) })
  c(`MI (nats)` = digamma(n) + digamma(3) - digamma(8) - mean(digamma(m)))
}))

# Leverage and Cook's distance (EDA influence screen)
.faq_print('leverage-and-cooks-distance', local({
  x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); f <- lm(y ~ x); h <- hatvalues(f); D <- cooks.distance(f)
  c(max_leverage = max(h), max_cooks = max(D), leverage_threshold = 2 * 2 / 10, n_high_leverage = sum(h > 0.4), n_high_cooks = sum(D > 1))
}))

# Variance inflation factor (VIF)
.faq_print('variance-inflation-factor', local({
  x1 <- c(1, 2, 3, 4, 5); x2 <- c(2, 1, 4, 3, 6); v <- diag(solve(cor(cbind(x1, x2))))
  c(`VIF x1` = v[[1]], `VIF x2` = v[[2]], baseline = 4 / 3, `flag threshold` = 40 / 3)
}))

# Residual normality (EDA)
.faq_print('residual-normality', local({
  x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); s <- shapiro.test(residuals(lm(y ~ x)))
  c(W = unname(s$statistic), p = s$p.value)
}))

# Clustering: stability across seeds and the shuffled baseline
.faq_print('clustering-stability', local({
  ari <- function(a, b) { t <- table(a, b); s <- sum(choose(t, 2)); sa <- sum(choose(rowSums(t), 2)); sb <- sum(choose(colSums(t), 2)); e <- sa * sb / choose(length(a), 2); (s - e) / ((sa + sb) / 2 - e) }
  L1 <- c(0, 0, 0, 1, 1, 1); L2 <- c(1, 1, 1, 0, 0, 0); L3 <- c(0, 0, 1, 1, 2, 2); a <- c(ari(L1, L2), ari(L1, L3), ari(L2, L3))
  c(`ARI L1-L2` = a[1], `ARI L1-L3` = a[2], `mean ARI` = mean(a), `min ARI` = min(a))
}))

# Clustering and the outcome: Cramér's V and eta-squared
.faq_print('clustering-and-the-outcome', local({
  e <- c(1, 1, 1, 1, 0, 0, 0, 0, 0, 1); k <- rep(1:2, each = 5); t <- table(k, e); y <- 1:10; g <- factor(rep(1:3, c(3, 3, 4))); a <- anova(lm(y ~ g))
  c(`chi-square p (Yates)` = chisq.test(t)$p.value, `Cramér's V` = sqrt(chisq.test(t, correct = FALSE)$statistic[[1]] / 10), `Kruskal-Wallis p` = kruskal.test(y, g)$p.value, `eta-squared` = a[1, 2] / sum(a[, 2]))
}))

# Univariate screening with a false discovery rate
.faq_print('univariate-screening', local({
  y <- c(1, 2, 3, 5); x1 <- c(2, 1, 4, 5); x2 <- c(3, 1, 2, 1); p <- c(cor.test(x1, y)$p.value, cor.test(x2, y)$p.value); q <- p.adjust(p, 'BH')
  c(`|r| x1` = abs(cor(x1, y)), `p x1` = p[1], `p x2` = p[2], `q x1` = q[1], `q x2` = q[2], kept = sum(q < 0.05))
}))

# LASSO path: the penalty chosen by cross-validation, and the predictors it keeps
.faq_print('lasso-path', local({
  X <- cbind(x1 = rep(c(1, -1), each = 4), x2 = rep(rep(c(1, -1), each = 2), 2), x3 = rep(c(1, -1), 4))
  y <- c(12.9, 12.4, 11.7, 10.8, 9.1, 8.9, 6.8, 9.0); folds <- c(1, 1, 2, 2, 3, 3, 4, 5)
  lasso <- function(X, y, a) { Xc <- scale(X, scale = FALSE); yc <- y - mean(y); b <- rep(0, ncol(X))
    repeat { old <- b; for (j in seq_along(b)) { z <- sum(Xc[, j] * (yc - Xc[, -j, drop = FALSE] %*% b[-j])) / nrow(X)
      b[j] <- sign(z) * max(abs(z) - a, 0) / mean(Xc[, j]^2) }; if (max(abs(b - old)) < 1e-14) break }
    list(b = b, b0 = mean(y) - sum(colMeans(X) * b)) }
  grid <- max(abs(crossprod(X, y - mean(y)))) / 8 * 10^(-3 * (0:99) / 99)
  cv <- sapply(grid, function(a) mean(sapply(1:5, function(k) { f <- lasso(X[folds != k, ], y[folds != k], a)
    mean((y[folds == k] - X[folds == k, , drop = FALSE] %*% f$b - f$b0)^2) })))
  a <- grid[which.min(cv)]; b <- lasso(X, y, a)$b
  c(alpha = a, b1 = b[1], b2 = b[2], b3 = b[3], kept = sum(abs(b) > 1e-10))
}))

# RFE-CV: recursive elimination with a cross-validated number of predictors
.faq_print('rfe-cv', local({
  X <- cbind(x1 = rep(c(1, -1), each = 4), x2 = rep(rep(c(1, -1), each = 2), 2), x3 = rep(c(1, -1), 4))
  y <- c(12.9, 12.4, 11.7, 10.8, 9.1, 8.9, 6.8, 9.0); folds <- c(1, 1, 2, 2, 3, 3, 4, 5)
  ridge <- function(X, y) { Xc <- scale(X, scale = FALSE)
    b <- drop(solve(crossprod(Xc) + diag(ncol(X)), crossprod(Xc, y - mean(y)))); list(b = b, b0 = mean(y) - sum(colMeans(X) * b)) }
  mse <- matrix(NA, 5, 3)
  for (k in 1:5) { S <- 1:3; tr <- folds != k
    repeat { f <- ridge(X[tr, S, drop = FALSE], y[tr]); mse[k, length(S)] <- mean((y[!tr] - X[!tr, S, drop = FALSE] %*% f$b - f$b0)^2)
      if (length(S) == 1) break; S <- S[-which.min(f$b^2)] } }
  cv <- colMeans(mse); m <- min(which(cv == min(cv)))
  S <- 1:3; out <- c(); while (length(S) > m) { d <- S[which.min(ridge(X[, S, drop = FALSE], y)$b^2)]; out <- c(out, d); S <- setdiff(S, d) }
  rank <- rep(1, 3); rank[rev(out)] <- seq_along(out) + 1
  c(b3 = unname(ridge(X, y)$b[3]), `mse 1` = cv[1], `mse 2` = cv[2], `mse 3` = cv[3], kept = m, `rank x3` = rank[3])
}))

# Stability selection (Meinshausen–Bühlmann) with a cutoff and an error bound
.faq_print('stability-selection', local({
  pars <- function(p, cutoff = NULL, q = NULL, PFER = NULL) {   # stabs::stabsel_parameters, assumption 'none'
    if (is.null(cutoff)) cutoff <- min(1, (q^2 / (PFER * p) + 1) / 2)
    if (is.null(q)) q <- floor(sqrt(PFER * (2 * cutoff - 1) * p))
    c(q = q, cutoff = cutoff, bound = q^2 / ((2 * cutoff - 1) * p)) }
  one <- pars(20, cutoff = 0.75, PFER = 1); two <- pars(20, cutoff = 0.8, q = 3)
  ever <- c(); chosen <- c()
  for (nz in list(3, c(3, 7), c(3, 7, 1, 9))) { if (length(union(ever, nz)) > one[['q']]) break; ever <- union(ever, nz); chosen <- nz }
  c(q = one[['q']], bound = one[['bound']], `bound, q = 3 and cutoff 0.8` = two[['bound']],
    `selected on this half` = length(chosen), kept = sum(c(92, 75, 74, 12) / 100 >= one[['cutoff']]))
}))

# Consensus features: kept by at least two of the selection methods
.faq_print('consensus-features', local({
  kept <- list(LASSO = c("a", "b", "c"), RFE = c("a", "b"), Univariate = c("a", "d"), Stability = c("a", "c"))
  n <- table(unlist(kept)); threshold <- max(2, length(kept) %/% 2)
  c(threshold = threshold, kept = sum(n >= threshold), `kept, LASSO alone` = sum(table(kept$LASSO) >= max(2, 1 %/% 2)))
}))

# Regression metrics: RMSE, MAE, R² and median absolute error
.faq_print('regression-metrics', local({
  y <- c(3, 5, 2, 7); p <- c(2.5, 5, 3, 8); e <- y - p
  c(MAE = mean(abs(e)), RMSE = sqrt(mean(e^2)), R2 = 1 - sum(e^2) / sum((y - mean(y))^2), MedianAE = median(abs(e)))
}))

# Accuracy and log loss
.faq_print('accuracy-and-log-loss', local({
  y <- c(0, 0, 1, 1, 1); pred <- c(0, 1, 1, 0, 1); p1 <- c(0.1, 0.6, 0.7, 0.4, 0.9)
  c(Accuracy = mean(pred == y), LogLoss = -mean(log(ifelse(y == 1, p1, 1 - p1))))
}))

# F1: the event class's F1, or macro F1 for three or more classes
.faq_print('f1-score', local({
  y <- c(rep("case", 4), rep("control", 6)); p <- c("case", "case", "case", "control", "case", rep("control", 5))
  f1 <- function(k) 2 * sum(p == k & y == k) / (2 * sum(p == k & y == k) + sum(p == k & y != k) + sum(p != k & y == k))
  c(F1 = f1("case"), F1_control = f1("control"),
    F1_weighted = mean(y == "case") * f1("case") + mean(y == "control") * f1("control"))
}))

# ROC-AUC: two classes, and macro one-vs-rest for three or more
.faq_print('roc-auc', local({
  auc <- function(s, e) mean(outer(s[e], s[!e], function(a, b) (a > b) + 0.5 * (a == b)))
  y3 <- c(0, 0, 0, 1, 1, 2); P <- rbind(c(.7, .2, .1), c(.5, .3, .2), c(.2, .5, .3), c(.3, .6, .1), c(.4, .4, .2), c(.1, .3, .6))
  a <- sapply(0:2, function(k) auc(P[, k + 1], y3 == k))
  c(AUC_binary = auc(c(0.1, 0.4, 0.35, 0.8), c(0, 0, 1, 1) == 1), AUC_macro = mean(a), AUC_weighted = sum(a * table(y3)) / length(y3))
}))

# Average precision (PR-AUC)
.faq_print('average-precision', local({
  y <- c(0, 0, 1, 1); p <- c(0.1, 0.4, 0.35, 0.8); o <- order(-p)
  tp <- cumsum(y[o]); P <- tp / seq_along(o); R <- tp / sum(y)
  c(AP = sum(diff(c(0, R)) * P), trapezoid = sum(diff(c(0, R)) * (c(1, P[-length(P)]) + P) / 2))
}))

# Cross-validation summaries and fold-by-fold differences
.faq_print('cross-validation-summaries', local({
  a <- c(2.0, 2.4, 2.2, 1.8, 2.6); b <- c(2.3, 2.5, 2.1, 2.2, 2.9); d <- b - a
  c(mean_A = mean(a), sd_A = sd(a), min_A = min(a), max_A = max(a), mean_delta = mean(d), min_delta = min(d), max_delta = max(d), best_better = sum(d > 0), sd_delta_export = sd(d), best_is_A = as.numeric(mean(a) < mean(b)))
}))

# Validity checks on residuals: pattern, spread and Q–Q
.faq_print('validity-residual-checks', local({
  i <- 1:20; p <- i; r <- (-1)^i * 0.25 * ceiling(i / 2); n <- 20; d <- r - mean(r)
  g1 <- mean(d^3) / mean(d^2)^1.5; g2 <- mean(d^4) / mean(d^2)^2 - 3
  c(spread_rho = cor(abs(r), p, method = 'spearman'), spread_warns = 1, G1 = g1 * sqrt(n * (n - 1)) / (n - 2), G2 = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3)), qq_warns = 0)
}))

# Validity checks on the fit: overfitting gap, fold stability, influential rows, events per parameter, separation
.faq_print('validity-fit-checks', local({
  x <- c(0, 1, 2, 3, 4, 8); y <- c(1, 2, 2, 4, 5, 4); D <- cooks.distance(lm(y ~ x))
  sep <- function(x, y) c(max(x[y == 0]) <= min(x[y == 1]), max(x[y == 0]) < min(x[y == 1]))   # one predictor, events on the right
  a <- sep(1:4, c(0, 0, 1, 1)); b <- sep(c(1, 2, 3, 3, 4, 5), c(0, 0, 0, 1, 1, 1))
  c(gap = 0.92 - 0.78, gap_warns = 1, epp = 30 / 4, epp_warns = 1, cook_max = max(D), cook_cut = qf(0.5, 2, 4), rows_above_cut = sum(D > qf(0.5, 2, 4)),
    `A separated` = a[1], `A complete` = a[2], `B separated` = b[1], `B complete` = b[2])
}))

# Calibration curve, Brier score, ECE and MCE
.faq_print('calibration-curve-brier-ece', local({
  y <- c(0, 1, 0, 0, 1, 1, 0, 1, 1, 1); p <- c(.12, .18, .3, .37, .55, .64, .7, .82, .86, .93)
  gaps <- function(b) { g <- abs(tapply(y, b, mean) - tapply(p, b, mean)); n <- table(b); list(g = g, n = n) }
  a <- gaps(pmin(floor(10 * (p + 1e-9)), 9))                                  # the app's rule
  k <- gaps(cut(p, seq(0, 1, 0.1), right = FALSE, include.lowest = TRUE))      # for contrast
  c(Brier = mean((p - y)^2), ECE = sum(a$n * a$g) / 10, MCE = max(a$g), bins_used = length(a$n),
    ECE_cut = sum(k$n * k$g, na.rm = TRUE) / 10)
}))

# Calibration slope and calibration-in-the-large
.faq_print('calibration-slope-and-citl', local({
  y <- c(1, 1, 0, 0, 0, 1, 1, 1, 0, 0); p <- rep(c(0.2, 0.6), each = 5); ctl <- glm.control(epsilon = 1e-14, maxit = 100)
  f1 <- glm(y ~ qlogis(p), binomial, control = ctl); f0 <- glm(y ~ offset(qlogis(p)), binomial, control = ctl)
  c(slope = coef(f1)[[2]], slope_se = sqrt(vcov(f1)[2, 2]), citl = coef(f0)[[1]], citl_se = sqrt(vcov(f0)[1, 1]), slope_figure = coef(f1)[[2]], citl_figure = coef(f0)[[1]])
}))

# C-statistic on the calibration figure
.faq_print('c-statistic', local({
  y <- c(0, 0, 1, 0, 1, 1); p <- c(0.2, 0.4, 0.4, 0.6, 0.7, 0.9); r <- rank(p)
  c(C = (sum(r[y == 1]) - 3 * 4 / 2) / (3 * 3))
}))

# Calibration of a continuous outcome: slope, calibration-in-the-large, R²
.faq_print('regression-calibration', local({
  y <- c(3, 5, 6, 10); p <- c(3, 4, 6, 7); f <- lm(y ~ p)
  c(slope = coef(f)[[2]], citl = coef(lm(y ~ 1 + offset(p)))[[1]], R2 = summary(f)$r.squared)
}))

# Decision curve: net benefit
.faq_print('decision-curve', local({
  y <- c(1, 0, 1, 0, 0); p <- c(0.9, 0.6, 0.4, 0.3, 0.1); nb <- function(t) mean(p >= t & y == 1) - mean(p >= t & y == 0) * t / (1 - t)
  c(`model_at_0.25` = nb(0.25), `model_at_0.5` = nb(0.5), `treat_all_at_0.25` = mean(y) - (1 - mean(y)) * 0.25 / 0.75, `treat_all_at_0.5` = mean(y) - (1 - mean(y)))
}))

# Bootstrap BCa confidence intervals
.faq_print('bootstrap-bca-intervals', local({
  b <- c(2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6); j <- c(4.75, 4.5, 4.25, 4, 2.5); t0 <- 4
  z0 <- qnorm(mean(b < t0)); d <- mean(j) - j; a <- sum(d^3) / (6 * sum(d^2)^1.5); z <- qnorm(c(0.025, 0.975))
  q <- quantile(b, pnorm(z0 + (z0 + z) / (1 - a * (z0 + z))), type = 7, names = FALSE)
  c(z0 = z0, a = a, lower = q[1], upper = q[2])
}))

# Residual summaries
.faq_print('residual-summaries', local({
  y <- c(10, 12, 9, 15, 14); p <- c(11, 11, 10, 12, 13); r <- y - p; d <- r - mean(r)
  c(mean_residual = mean(r), std_residual = sd(r), median_residual = median(r), q25 = quantile(r, 0.25, names = FALSE), q75 = quantile(r, 0.75, names = FALSE), iqr = IQR(r), q95 = quantile(r, 0.95, names = FALSE), skew = mean(d^3) / mean(d^2)^1.5, residual_vs_predicted_corr = cor(r, p))
}))

# Residuals by bin of the predicted value
.faq_print('residuals-by-bin', local({
  y <- c(10, 12, 9, 15, 14, 20); p <- c(11, 11, 10, 12, 13, 17); e <- p - y
  b <- cut(p, c(min(p) - 1e-9, quantile(p, 0.5, type = 7), max(p) + 1e-9), right = FALSE)
  f <- function(k) c(n = sum(b == levels(b)[k]), mae = mean(abs(e[b == levels(b)[k]])), rmse = sqrt(mean(e[b == levels(b)[k]]^2)), bias = mean(e[b == levels(b)[k]]))
  v <- c(f(1), f(2)); names(v) <- c(paste0('low_', c('n', 'mae', 'rmse', 'bias')), paste0('high_', c('n', 'mae', 'rmse', 'bias'))); v
}))

# Bland–Altman agreement between two models
.faq_print('bland-altman', local({
  d <- c(10, 12, 11, 14, 13) - c(9, 12, 12, 12, 12)
  c(mean_diff = mean(d), std_diff = sd(d), loa_low = mean(d) - 1.96 * sd(d), loa_high = mean(d) + 1.96 * sd(d), n_outside_loa = sum(abs(d - mean(d)) > 1.96 * sd(d)))
}))

# Permutation importance
.faq_print('permutation-importance', local({
  x <- 1:6; s <- rbind(c(5, 1, 6, 3, 2, 4), c(3, 1, 2, 6, 5, 4), c(3, 1, 4, 5, 2, 6))
  d <- apply(s, 1, function(z) sum((x - z)^2)) / sum((x - mean(x))^2)
  c(x1_repeat_1 = d[1], x1_repeat_2 = d[2], x1_repeat_3 = d[3], x1_importance = mean(d), x1_sd = sd(d), x1_std_sklearn = sqrt(mean((d - mean(d))^2)), x2_importance = 0)
}))

# Partial dependence
.faq_print('partial-dependence', local({
  d <- data.frame(x1 = 1:5, x2 = c(3, 1, 4, 2, 5)); d$y <- 1 + 2 * d$x1 + d$x2; f <- lm(y ~ x1 + x2, d)
  v <- sapply(1:5, function(g) mean(predict(f, transform(d, x1 = g)))); names(v) <- paste0('PD(x1 = ', 1:5, ')'); v
}))

# SHAP values
.faq_print('shap-values', local({
  x1 <- 1:5; x2 <- c(3, 1, 4, 2, 5); y <- 1 + 2 * x1 + x2; b <- coef(lm(y ~ x1 + x2))
  L <- mean(y[x1 <= 2.5]); R <- mean(y[x1 > 2.5]); E <- mean(ifelse(x1 <= 2.5, L, R))
  c(`linear E[f]` = mean(fitted(lm(y ~ x1 + x2))), `linear phi x1, row 1` = b[[2]] * (x1[1] - mean(x1)), `linear phi x2, row 5` = b[[3]] * (x2[5] - mean(x2)), `tree E[f]` = E, `tree phi x1, row 1` = L - E, `tree phi x1, row 5` = R - E, `tree phi x2, row 5` = 0)
}))

# Subgroup analysis: the test-set metric within each group, with BCa intervals
.faq_print('subgroup-analysis', local({
  miss <- c(1, -1, 2, -2, 0, 0, 3, -1, 1, -1, 1, 0.5, -0.5, 1); g <- rep(c("F", "M", "X"), c(6, 5, 3))
  rmse <- tapply(miss, g, function(e) sqrt(mean(e^2)))
  c(overall = sqrt(mean(miss^2)), F = rmse[["F"]], M = rmse[["M"]], `groups shown` = sum(table(g) >= 5))
}))

# GLM coefficients: each level of a categorical predictor against a reference level
.faq_print('glm-coefficients', local({
  smoke <- factor(rep(c("current", "former", "never"), c(3, 3, 4))); y <- c(130, 134, 138, 126, 128, 130, 118, 122, 120, 124)
  b <- coef(lm(y ~ smoke))
  c(intercept = b[[1]], former = b[["smokeformer"]], never = b[["smokenever"]],
    `rank with every level kept` = qr(cbind(1, model.matrix(~ smoke - 1)))$rank)
}))

# Seed sensitivity: mean, SD, range and coefficient of variation across seeds
.faq_print('seed-sensitivity', local({
  m <- c(1.00, 1.99, 2.23, 5.56)
  c(mean = mean(m), sd = round(sd(m), 4), min = min(m), max = max(m), cv_percent = 100 * round(sd(m), 4) / round(mean(m), 4), robust_10pct = as.numeric(all(abs(m - 2) / 2 <= 0.1)))
}))

# Table 1: summaries, standardized differences, test choice and q-values
.faq_print('table-one', local({
  a <- c(40, 45, 50); b <- c(55, 58, 60); ys <- c(2, 1) / 3; site <- matrix(c(2, 0, 0, 2, 1, 1), 3, byrow = TRUE)
  p <- c(age = wilcox.test(a, b)$p.value, site = fisher.test(site)$p.value, smoker = fisher.test(matrix(c(1, 2, 2, 1), 2))$p.value); q <- p.adjust(p, 'BH')
  S <- matrix(c(1, -1, -1, 2), 2) / 9; Tv <- c(-2/3, 0)
  c(`SMD age` = abs(mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2), `SMD site` = sqrt(drop(t(Tv) %*% solve(S) %*% Tv)), `SMD smoker` = abs(diff(ys)) / sqrt(sum(ys * (1 - ys)) / 2), `p age` = p[['age']], `q age` = q[['age']], `p site` = p[['site']], `q site` = q[['site']], `p smoker` = p[['smoker']], `q smoker` = q[['smoker']])
}))

# Welch's t-test
.faq_print('welch-t-test', local({
  w <- t.test(c(1, 2, 3), c(3, 4, 5)); w2 <- t.test(c(1, 2, 3), c(2, 6, 10))
  c(t = unname(w$statistic), df = unname(w$parameter), p = w$p.value, `Welch df, second pair` = unname(w2$parameter), `Welch p, second pair` = w2$p.value, `Student p, second pair` = t.test(c(1, 2, 3), c(2, 6, 10), var.equal = TRUE)$p.value)
}))

# Paired t-test
.faq_print('paired-t-test', local({
  d <- c(1, 2, 3, 6, 3); w <- t.test(d)
  c(t = unname(w$statistic), p = w$p.value)
}))

# Welch's ANOVA
.faq_print('welch-anova', local({
  v <- c(1, 2, 3, 2, 4, 6, 5, 6, 7); g <- factor(rep(1:3, each = 3)); w <- oneway.test(v ~ g)
  c(F = unname(w$statistic), df1 = unname(w$parameter[1]), df2 = unname(w$parameter[2]), p = w$p.value)
}))

# Wilcoxon signed-rank test (as R 4.6.0)
.faq_print('wilcoxon-signed-rank', local({
  d1 <- c(1, 2, 2, 3, -1, 4, 5, 5, -2, 6); d2 <- c(0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9)
  a <- wilcox.test(d1); b <- wilcox.test(d2); a0 <- wilcox.test(d1, exact = FALSE); b0 <- wilcox.test(d2, exact = FALSE); s2 <- wilcox.test(d2[d2 != 0])
  c(V = unname(a$statistic), p = a$p.value, `V (zeros)` = unname(b$statistic), `p (zeros)` = b$p.value, `R 4.0-4.5 p` = a0$p.value, `R 4.0-4.5 p (zeros)` = b0$p.value, `SciPy statistic` = 55 - unname(a$statistic), `SciPy p` = a$p.value, `SciPy statistic (zeros)` = 36 - unname(s2$statistic), `SciPy p (zeros)` = s2$p.value)
}))

# Wilcoxon rank-sum (Mann–Whitney) test (as R 4.6.0)
.faq_print('mann-whitney', local({
  a <- wilcox.test(c(1, 2, 2), c(2, 3, 4)); b <- wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8))
  c(W = unname(a$statistic), p = a$p.value, `normal approximation p (contrast)` = wilcox.test(c(1, 2, 2), c(2, 3, 4), exact = FALSE)$p.value, `W, larger example` = unname(b$statistic), `p, larger example` = b$p.value, `SciPy p, larger example` = wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8), exact = FALSE)$p.value)
}))

# Kruskal–Wallis test
.faq_print('kruskal-wallis', local({
  w <- kruskal.test(list(c(1, 3, 5), c(2, 4, 7), c(6, 8, 9, 10)))
  c(H = unname(w$statistic), p = w$p.value)
}))

# Pearson's chi-square test (Yates on a 2×2)
.faq_print('chi-square', local({
  m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); a <- chisq.test(m); b <- chisq.test(m, correct = FALSE); c3 <- chisq.test(m3)
  c(`X2 (Yates)` = unname(a$statistic), `p (Yates)` = a$p.value, `smallest expected` = min(a$expected), `X2 uncorrected (contrast)` = unname(b$statistic), `p uncorrected (contrast)` = b$p.value, `X2, 2x3` = unname(c3$statistic), `p, 2x3` = c3$p.value, `df, 2x3` = unname(c3$parameter))
}))

# Cramér's V
.faq_print('cramers-v', local({
  m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); v <- function(t, ...) sqrt(unname(chisq.test(t, ...)$statistic) / (sum(t) * (min(dim(t)) - 1)))
  c(`V, 2x2` = v(m, correct = FALSE), `V, 2x3` = v(m3), `V from the Yates X2 (contrast)` = v(m))
}))

# Fisher's exact test and its conditional odds ratio
.faq_print('fisher-exact', local({
  f <- fisher.test(matrix(c(1, 1, 1, 5), 2))
  c(p = f$p.value, `odds ratio (conditional MLE)` = unname(f$estimate), `CI lower` = f$conf.int[1], `CI upper` = f$conf.int[2], `ad/bc (contrast)` = 5)
}))

# Shapiro–Wilk normality test
.faq_print('shapiro-wilk', local({
  s <- shapiro.test(c(1, 2, 4))
  c(W = unname(s$statistic), p = s$p.value)
}))

# Correlation tests: Pearson, Spearman and Kendall
.faq_print('correlation-tests', local({
  x <- c(1, 2, 3, 4); y <- c(2, 1, 4, 3); a <- cor.test(x, y); b <- cor.test(x, y, method = 'spearman', exact = FALSE); k <- cor.test(x, y, method = 'kendall')
  c(`pearson r` = unname(a$estimate), `pearson p` = a$p.value, `spearman r` = unname(b$estimate), `spearman p` = b$p.value, `kendall r` = unname(k$estimate), `kendall p` = k$p.value)
}))

# Multiplicity: expected false positives, family-wise error, and adjusted p-values
.faq_print('multiplicity', local({
  p <- c(0.01, 0.02, 0.03, 0.5); bh <- p.adjust(p, 'BH')
  c(`expected by chance (20 tests)` = 0.05 * 20, `FWER (20 tests)` = 1 - 0.95^20, `BH q1` = bh[1], `BH q2` = bh[2], `BH q3` = bh[3], `BH q4` = bh[4], `Holm q2` = p.adjust(p, 'holm')[2], `Bonferroni q3` = p.adjust(p, 'bonferroni')[3])
}))
