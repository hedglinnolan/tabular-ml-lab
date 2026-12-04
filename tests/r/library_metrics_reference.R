# Reported performance metrics, recomputed in base R from predictions:
# ml/eval.py calculate_regression_metrics and calculate_classification_metrics
# (which call scikit-learn), F1 as fix/f1-means-the-positive-class defines it
# (ml/eval.py f1_metric), and the Brier score of ml/calibration.py.
#
# WHAT IT CHECKS.
#   Regression: RMSE, MAE, R^2 = 1 - SSE / SST, median absolute error.
#   Binary: accuracy at the model's labels; F1 of the positive class (the label
#   that sorts last); ROC AUC; average precision; log loss; Brier score.
#   Three classes: macro F1 (unweighted mean of the per-class F1s); macro
#   one-vs-rest ROC AUC; log loss, also when the evaluated rows lack a class.
#
# R DEFINITION. Each written out in base R from its published definition:
#   F1 = 2 TP / (2 TP + FP + FN) (van Rijsbergen 1979);
#   ROC AUC = the Mann-Whitney concordance with mid-ranks (Hanley & McNeil
#     1982), the value pROC::auc reports; one-vs-rest: each class against the
#     rest on its own probability column, averaged without weights;
#   average precision = sum over the distinct scores, highest first, of
#     (recall_k - recall_(k-1)) * precision_k, the step-wise definition in the
#     scikit-learn user guide (not the trapezoidal area under the PR curve);
#   log loss = -mean(log p[i, class of i]); Brier = mean((p - y)^2).
#   The probabilities are dyadic fractions, so every row sums to exactly 1.
#
# PYTHON PINS.
#   tests/test_library_metrics_match_r.py on this branch, against main: the
#     regression metrics, accuracy, ROC AUC (binary and macro one-vs-rest),
#     average precision, log loss with every class present, Brier. The F1 and
#     absent-class log-loss tests there run once the fixing branches are merged
#     (they are skipped on main, whose F1 is the support-weighted F1 and whose
#     log loss raises when a class is absent).
#   tests/test_f1_means_the_positive_class.py on fix/f1-means-the-positive-class
#     pins hand-worked F1 values; the last block below reproduces them.
#   tests/test_log_loss_knows_its_classes.py on fix/log-loss-knows-its-classes.
#
# Run: Rscript --vanilla tests/r/library_metrics_reference.R

show <- function(name, x) cat(sprintf("%-38s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

# Regression
obs <- c(3.2, 5.1, 2.7, 8.4, 6.0, 4.4, 7.9, 5.5, 3.8, 6.7, 9.1, 4.9)
pred <- c(3.0, 5.6, 3.1, 7.7, 6.2, 4.0, 8.5, 5.1, 4.3, 6.9, 8.2, 5.0)
e <- obs - pred
show("RMSE", sqrt(mean(e^2)))
show("MAE", mean(abs(e)))
show("R^2", 1 - sum(e^2) / sum((obs - mean(obs))^2))
show("median absolute error", median(abs(e)))

# Binary
y <- c(0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1)
p <- c(0.125, 0.25, 0.625, 0.375, 0.875, 0.5, 0.5, 0.75, 0.0625, 0.9375,
       0.375, 0.6875, 0.8125, 0.3125, 0.1875, 0.5625)
lab <- as.integer(p >= 0.5)
show("accuracy", mean(lab == y))
f1 <- function(truth, guess, k) {
  tp <- sum(guess == k & truth == k); fp <- sum(guess == k & truth != k)
  fn <- sum(guess != k & truth == k)
  2 * tp / (2 * tp + fp + fn)
}
show("F1, positive class 1", f1(y, lab, 1))
auc <- function(truth, score) {
  r <- rank(score); n1 <- sum(truth); n0 <- sum(!truth)
  (sum(r[truth]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
show("ROC AUC", auc(y == 1, p))
ap <- function(truth, score) {
  th <- sort(unique(score), decreasing = TRUE)
  prec <- vapply(th, function(t) sum(truth[score >= t]) / sum(score >= t), 0)
  rec <- vapply(th, function(t) sum(truth[score >= t]) / sum(truth), 0)
  sum(diff(c(0, rec)) * prec)
}
show("average precision", ap(y, p))
show("log loss", -mean(ifelse(y == 1, log(p), log(1 - p))))
show("Brier", mean((p - y)^2))

# Three classes; columns are the probabilities of classes 0, 1, 2.
y3 <- c(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2)
P3 <- matrix(c(0.5, 0.25, 0.25,
               0.25, 0.625, 0.125,
               0.125, 0.25, 0.625,
               0.375, 0.5, 0.125,
               0.1875, 0.5, 0.3125,
               0.25, 0.25, 0.5,
               0.6875, 0.1875, 0.125,
               0.5, 0.375, 0.125,
               0.125, 0.4375, 0.4375,
               0.75, 0.125, 0.125,
               0.3125, 0.375, 0.3125,
               0.0625, 0.1875, 0.75), ncol = 3, byrow = TRUE)
stopifnot(all(rowSums(P3) == 1))
lab3 <- c(0, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 2)     # the model's labels
show("accuracy, 3 classes", mean(lab3 == y3))
show("macro F1", mean(vapply(0:2, function(k) f1(y3, lab3, k), 0)))
show("per-class one-vs-rest AUC", vapply(0:2, function(k) auc(y3 == k, P3[, k + 1]), 0))
show("macro one-vs-rest AUC", mean(vapply(0:2, function(k) auc(y3 == k, P3[, k + 1]), 0)))
show("log loss, 3 classes", -mean(log(P3[cbind(seq_along(y3), y3 + 1)])))
keep <- y3 != 2                                      # rows without class 2
show("log loss, class 2 absent", -mean(log(P3[cbind(which(keep), y3[keep] + 1)])))

# The hand-worked cases pinned on fix/f1-means-the-positive-class.
yb <- c(rep(1, 10), rep(0, 90)); pb <- c(rep(1, 6), rep(0, 4), rep(1, 3), rep(0, 87))
show("branch case: positive-class F1 (12/19)", f1(yb, pb, 1))
ym <- c(0, 0, 0, 0, 1, 1, 1, 2, 2, 2); pm <- c(0, 0, 1, 2, 1, 1, 0, 2, 2, 1)
show("branch case: macro F1 (38/63)", mean(vapply(0:2, function(k) f1(ym, pm, k), 0)))
cat(R.version.string, "\n")
