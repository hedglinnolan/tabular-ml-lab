# Bland-Altman agreement: ml/eval.py analyze_bland_altman and
# visualizations.py plot_bland_altman.
#
# WHAT IT CHECKS. Mean difference, SD of the differences, and the 95% limits of
# agreement, mean +/- 1.96 SD, with the count outside them.
#
# R DEFINITION. Bland & Altman (1986), Lancet 1:307-310, as the package
# BlandAltmanLeh computes it in bland.altman.stats (reference manual:
# diffs <- group1 - group2; critical.diff <- two * sd(diffs), two = 1.96;
# limits mean(diffs) -/+ critical.diff). Written out in base R; sd() is the
# sample SD (divisor n - 1). BlandAltmanLeh is not installed here.
#
# PYTHON PIN. tests/test_bland_altman_uses_the_sample_sd.py on branch
# fix/bland-altman-uses-the-sample-sd (R_MEAN, R_SD, R_LOA, tolerance 1e-12).
# main divides by n (np.std), which is the "divisor n" line below.
#
# Run: Rscript --vanilla tests/r/bland_altman_reference.R

show <- function(name, x) cat(sprintf("%-30s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

a <- c(10.2, 11.5, 9.8, 12.1, 10.9, 11.0, 9.5, 12.4)
b <- c(10.0, 11.9, 9.1, 12.0, 11.3, 10.4, 9.9, 12.0)
d <- a - b
m <- mean(d)
s <- sd(d)
loa <- m + c(-1.96, 1.96) * s
show("mean difference", m)
show("sd(d), divisor n - 1", s)
show("limits of agreement", loa)
show("n outside the limits", sum(d < loa[1] | d > loa[2]))
s0 <- sqrt(mean((d - m)^2))
show("SD with divisor n (main)", s0)
show("limits with divisor n (main)", m + c(-1.96, 1.96) * s0)
cat(R.version.string, "\n")
