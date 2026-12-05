# The unpenalized GLM's reference level: ml/pipeline.py onehot_drop_for("glm"),
# models/glm.py GLMWrapper (both branches).
#
# WHAT IT CHECKS. With an intercept, one-hot columns for every level of a
# categorical feature sum to the intercept column, so the design matrix is
# singular and the level coefficients have no unique values. The app now drops
# one reference level per categorical feature for an unpenalized linear model:
# the first level in sorted order, which is also what R does. The intercept and
# every coefficient must then equal R's.
#
# R DEFINITION. Base R stats::lm and stats::glm(family = binomial) with the
# default treatment contrasts (contr.treatment): a factor's first level, in
# sorted order, is the reference. glm at epsilon = 1e-12.
#
# DATA. 36 rows built by integer arithmetic, no random numbers, so the Python
# test builds the same rows: a numeric x, a two-level sex (F, M) and a
# three-level smoke (current, former, never).
#
# PYTHON PIN. tests/test_the_unpenalized_glm_gets_a_reference_level.py
# (R_OLS, R_LOGIT; tolerance 1e-9 for OLS and 1e-6 for the logistic fit,
# whose lbfgs stops on a gradient tolerance of 1e-8).
#
# Run: Rscript --vanilla tests/r/glm_reference_level_reference.R

show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

i <- 0:35
x <- ((i * 7) %% 11) + 0.5 * ((i * 3) %% 5)
sex <- factor(ifelse(i %% 3 == 0, "F", "M"))
smoke <- factor(c("current", "former", "never")[((i * 5) %% 7) %% 3 + 1])
noise <- (((i * 13) %% 9) - 4) / 3
eff <- c(current = 0, former = -1.2, never = 0.7)
y <- 1.5 + 0.8 * x + 2 * (sex == "M") + eff[as.character(smoke)] + noise
z <- 0.4 * x - 2 + 1.0 * (sex == "M") + c(current = 0, former = -0.8, never = 0.6)[as.character(smoke)] +
  (((i * 11) %% 13) - 6) / 2.5
yb <- as.integer(z > 0)
d <- data.frame(x = x, sex = sex, smoke = smoke, y = unname(y), yb = yb)

cat("levels sex:   ", levels(d$sex), "\n")
cat("levels smoke: ", levels(d$smoke), "\n")
show("events (yb = 1)", sum(d$yb))

# What the app built before: the first level dropped for the two-level sex
# only, every level of smoke kept, and an intercept. Singular.
before <- cbind(1, d$x, as.numeric(d$sex == "M"), model.matrix(~ smoke - 1, d))
show("before: columns, rank", c(ncol(before), qr(before)$rank))

ols <- lm(y ~ x + sex + smoke, data = d)
show("OLS coef", coef(ols))
cat("OLS names:", names(coef(ols)), "\n")

logit <- glm(yb ~ x + sex + smoke, family = binomial, data = d,
             control = glm.control(epsilon = 1e-12, maxit = 100))
show("logit coef", coef(logit))
show("logit converged", as.integer(logit$converged))
show("logit fitted range", range(fitted(logit)))
cat(R.version.string, "\n")
