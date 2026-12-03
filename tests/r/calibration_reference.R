# Reference values for the calibration checks in ml/model_validity.py.
#
# Base R only (stats::glm). Run with:
#   Rscript --vanilla tests/r/calibration_reference.R
#
# The data are built from a deterministic low-discrepancy sequence, not from a
# random number generator, so R and Python construct exactly the same rows.
# tests/test_validity_checks_from_known_truth.py builds them the same way and
# pins the numbers this script prints.

frac <- function(v) v - floor(v)

scenario <- function(n, a, b) {
  i <- 0:(n - 1)
  lp <- -3 + 6 * frac(i * 0.7548776662466927)        # the model's logit
  p_true <- 1 / (1 + exp(-(a + b * lp)))             # the truth
  u <- frac(i * 0.6180339887498949 + 0.5)
  y <- as.integer(u < p_true)
  # glm's default tolerance (1e-8 on the deviance) stops while the
  # coefficients are still moving in the fifth decimal, and the standard error
  # it reports is read at the previous iterate's weights. A tight tolerance
  # makes both the converged maximum-likelihood values.
  ctl <- glm.control(epsilon = 1e-14, maxit = 100)
  slope_fit <- glm(y ~ lp, family = binomial, control = ctl)
  citl_fit <- glm(y ~ 1 + offset(lp), family = binomial, control = ctl)
  s <- summary(slope_fit)$coefficients
  k <- summary(citl_fit)$coefficients
  cat(sprintf("%s slope=%.12f slope_se=%.12f joint_intercept=%.12f citl=%.12f citl_se=%.12f events=%d\n",
              paste0("n", n, "_a", a, "_b", b),
              s["lp", "Estimate"], s["lp", "Std. Error"],
              s["(Intercept)", "Estimate"],
              k["(Intercept)", "Estimate"], k["(Intercept)", "Std. Error"],
              sum(y)))
}

scenario(400, 0, 1)      # well calibrated
scenario(400, 0.4, 0.6)  # too extreme and too low
scenario(400, -0.5, 1)   # right spread, risks too high
