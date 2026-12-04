# Calibration slope and calibration-in-the-large: ml/calibration.py
# weak_calibration (classification) and calibration_regression (regression).
#
# WHAT IT CHECKS.
#   Classification: the slope of the logistic model of the outcome on the logit
#   of the predicted risk, and calibration-in-the-large, the intercept of the
#   same model with the slope fixed at 1 (an offset).
#   Regression: the slope of the OLS line of observed on predicted, its R^2, and
#   calibration-in-the-large, the intercept with the slope fixed at 1, which is
#   mean(observed - predicted).
#
# R DEFINITION. Base R stats::glm and stats::lm, as Van Calster et al. (2016,
# J Clin Epidemiol 74:167-176) and Steyerberg (Clinical Prediction Models,
# 2nd ed., ch. 15) define the two quantities; the same pair rms::val.prob
# reports as "Slope" and (with the offset model) "Intercept". rms is not
# installed; the glm calls are its definition.
#   slope <- coef(glm(y ~ qlogis(p), family = binomial))[2]
#   citl  <- coef(glm(y ~ offset(qlogis(p)), family = binomial))[1]
#   slope <- coef(lm(obs ~ pred))[2];  citl <- coef(lm(obs ~ offset(pred)))[1]
# glm is run at its default tolerance (what the branch test pins, to 1e-6) and
# at epsilon = 1e-14, which gives the converged maximum-likelihood values.
#
# DATA. tests/r/fixtures/calibration_binary.csv and calibration_continuous.csv,
# written by tests/r/fixtures/write_fixtures.py from the generators in the
# branch test.
#
# PYTHON PIN. tests/test_calibration_intercept_is_calibration_in_the_large.py on
# branch fix/calibration-intercept-is-calibration-in-the-large (R_CLS_SLOPE,
# R_CLS_CITL at 1e-6; R_REG_SLOPE, R_REG_CITL, R_REG_R2 at 1e-9). main reports
# the joint-fit intercept instead of calibration-in-the-large, the "joint
# intercept" lines below.
#
# Run: Rscript --vanilla tests/r/calibration_slope_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-40s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

b <- read.csv(file.path(here, "fixtures", "calibration_binary.csv"))
lp <- qlogis(b$p)
tight <- glm.control(epsilon = 1e-14, maxit = 100)
for (ctl in list(default = glm.control(), tight = tight)) {
  tag <- if (ctl$epsilon < 1e-10) "epsilon 1e-14" else "glm default"
  joint <- glm(b$y ~ lp, family = binomial, control = ctl)
  citl <- glm(b$y ~ 1 + offset(lp), family = binomial, control = ctl)
  show(paste0("classification slope (", tag, ")"), coef(joint)[2])
  show(paste0("classification CITL (", tag, ")"), coef(citl)[1])
  show(paste0("joint intercept, main (", tag, ")"), coef(joint)[1])
}

# Separation: the slope has no finite MLE; the offset model still does.
p_sep <- c(0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9)
y_sep <- c(0, 0, 0, 0, 1, 1, 1, 1)
citl_sep <- glm(y_sep ~ 1 + offset(qlogis(p_sep)), family = binomial, control = tight)
show("separated data: CITL", coef(citl_sep)[1])

r <- read.csv(file.path(here, "fixtures", "calibration_continuous.csv"))
ols <- lm(obs ~ pred, data = r)
show("regression slope", coef(ols)[2])
show("regression CITL = mean(obs - pred)", mean(r$obs - r$pred))
show("regression CITL via offset lm", coef(lm(obs ~ offset(pred), data = r))[1])
show("regression R^2", summary(ols)$r.squared)
show("OLS intercept, main", coef(ols)[1])
cat(R.version.string, "\n")
