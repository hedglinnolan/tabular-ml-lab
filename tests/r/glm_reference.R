# The GLM model's logistic branch: models/glm.py GLMWrapper(task_type =
# "classification").
#
# WHAT IT CHECKS. The intercept and coefficients of the unpenalized
# maximum-likelihood logistic fit. (The regression branch is scikit-learn's
# LinearRegression, ordinary least squares, unchanged on every branch.)
#
# R DEFINITION. Base R stats::glm(family = binomial), at its default tolerance
# and at epsilon = 1e-12.
#
# DATA. tests/r/fixtures/glm_logistic.csv, written by
# tests/r/fixtures/write_fixtures.py from the generator in the branch test.
#
# PYTHON PIN. tests/test_the_glm_is_unpenalized.py on branch
# fix/the-glm-is-unpenalized (R_INTERCEPT, R_COEF, tolerance 1e-6: scikit-learn's
# lbfgs stops on a gradient tolerance of 1e-8). main fits scikit-learn's
# default L2 penalty (C = 1), so its coefficients are shrunk.
#
# Run: Rscript --vanilla tests/r/glm_reference.R

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

d <- read.csv(file.path(here, "fixtures", "glm_logistic.csv"))
show("coef, glm default", coef(glm(y ~ x1 + x2 + x3, family = binomial, data = d)))
show("coef, epsilon 1e-12",
     coef(glm(y ~ x1 + x2 + x3, family = binomial, data = d,
              control = glm.control(epsilon = 1e-12, maxit = 100))))
cat(R.version.string, "\n")
