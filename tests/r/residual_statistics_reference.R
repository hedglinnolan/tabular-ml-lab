# Residual statistics: ml/eval.py analyze_residuals, analyze_residuals_extended,
# analyze_pred_vs_actual, analyze_residuals_stratified.
#
# WHAT IT CHECKS (residual = observed - predicted; error = predicted - observed).
#   Mean, median, minimum, maximum of the residuals; the 5th, 25th, 75th and
#   95th percentiles and the IQR; the skewness g1; the Pearson correlation of
#   the residual with the prediction. The SD is checked by sample_sd_reference.R.
#   analyze_pred_vs_actual: the correlation of observed and predicted, the mean
#   error by quintile, the largest over- and under-prediction, the mean error.
#   analyze_residuals_stratified: five equal-frequency bins, [lo, hi), with per
#   bin n, MAE, RMSE and mean error.
#
# BINNING. main bins on the OBSERVED value; feat/the-train-page-separates-
# performance-from-validity (K7) bins on the PREDICTED value (both functions).
# Data set A has observed and predicted in the same rank order, so both
# binnings put the same rows in the same bins and the numbers hold on either
# branch. Data set B does not: its two blocks differ, and K7's block is the one
# that applies once K7 is merged.
#
# R DEFINITION. Base R: quantile(type = 7) (Hyndman & Fan 1996, the linear
# interpolation np.percentile uses), cor(), mean(), median(); skewness
# g1 = m3 / m2^1.5 with moments about the mean divided by n (Joanes & Gill
# 1998, the definition of e1071::skewness(type = 1); e1071 is not installed);
# bins by cut(right = FALSE). The quantile probabilities are written
# c(0, 20, 40, 60, 80, 100) / 100, the same divisions NumPy makes.
#
# PYTHON PIN. tests/test_residual_statistics_match_r.py on this branch (data
# set A against main; data set B's predicted-value bins run once the function
# takes `by`, i.e. after K7 is merged).
#
# Run: Rscript --vanilla tests/r/residual_statistics_reference.R

show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

yt <- c(12.1, 15.3, 9.8, 20.4, 17.6, 11.2, 14.0, 22.9, 18.8, 13.5,
        16.1, 10.4, 19.7, 21.3, 8.9, 15.9, 12.8, 17.0, 23.8, 14.6)
pert <- c(0.03, -0.02, 0.01, -0.04, 0.02, 0.05, -0.01, -0.03, 0.04, 0.00,
          -0.05, 0.02, 0.01, -0.02, 0.03, -0.04, 0.05, -0.01, 0.02, -0.03)
yp_a <- 0.8 * yt + 3 + pert
noise <- c(1.5, -2.0, 0.8, -1.1, 2.3, -0.4, 1.9, -2.6, 0.6, -1.4,
           2.8, -0.9, 1.2, -1.7, 0.3, 2.1, -2.2, 1.0, -0.6, 1.6)
yp_b <- 0.7 * yt + 4 + noise

g1 <- function(x) { d <- x - mean(x); mean(d^3) / mean(d^2)^1.5 }
pcts <- c(0, 20, 40, 60, 80, 100) / 100

residual_stats <- function(tag, yt, yp) {
  r <- yt - yp
  show(paste(tag, "mean, median, min, max"), c(mean(r), median(r), min(r), max(r)))
  q <- quantile(r, c(5, 25, 75, 95) / 100, type = 7, names = FALSE)
  show(paste(tag, "q5 q25 q75 q95"), q)
  show(paste(tag, "IQR"), q[3] - q[2])
  show(paste(tag, "skewness g1"), g1(r))
  show(paste(tag, "cor(residual, predicted)"), cor(r, yp))
  show(paste(tag, "cor(observed, predicted)"), cor(yt, yp))
  e <- yp - yt
  show(paste(tag, "mean error, max over, max under"), c(mean(e), max(e), min(e)))
}

quintile_bias <- function(yt, yp, v) {
  edges <- quantile(v, pcts, type = 7, names = FALSE)
  edges[6] <- edges[6] + 1e-9
  b <- cut(v, edges, right = FALSE, labels = FALSE)
  vapply(1:5, function(i) if (any(b == i)) mean((yp - yt)[b == i]) else 0, 0)
}

stratified <- function(tag, yt, yp, v) {
  edges <- unique(quantile(v, pcts, type = 7, names = FALSE))
  edges[1] <- min(edges[1], min(v) - 1e-9)
  edges[length(edges)] <- max(edges[length(edges)], max(v) + 1e-9)
  b <- cut(v, edges, right = FALSE, labels = FALSE)
  e <- yp - yt
  k <- length(edges) - 1
  show(paste(tag, "bin n"), tabulate(b, k))
  show(paste(tag, "bin MAE"), vapply(1:k, function(i) mean(abs(e[b == i])), 0))
  show(paste(tag, "bin RMSE"), vapply(1:k, function(i) sqrt(mean(e[b == i]^2)), 0))
  show(paste(tag, "bin mean error"), vapply(1:k, function(i) mean(e[b == i]), 0))
}

residual_stats("A", yt, yp_a)
show("A quintile bias (either binning)", quintile_bias(yt, yp_a, yt))
stopifnot(identical(cut(yt, unique(quantile(yt, pcts, type = 7)), labels = FALSE),
                    cut(yp_a, unique(quantile(yp_a, pcts, type = 7)), labels = FALSE)))
stratified("A", yt, yp_a, yt)

residual_stats("B", yt, yp_b)
show("B quintile bias, by observed (main)", quintile_bias(yt, yp_b, yt))
show("B quintile bias, by predicted (K7)", quintile_bias(yt, yp_b, yp_b))
stratified("B by observed (main)", yt, yp_b, yt)
stratified("B by predicted (K7)", yt, yp_b, yp_b)
cat(R.version.string, "\n")
