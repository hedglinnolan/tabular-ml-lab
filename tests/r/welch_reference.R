# Welch's two-sample t-test and Welch's one-way ANOVA: ml/stats_tests.py
# welch_t_test, two_sample_location_test, welch_anova, k_sample_location_test,
# and Table 1 (ml/table_one.py), which calls them.
#
# WHAT IT CHECKS. t, Welch-Satterthwaite df and two-sided p; Welch's F, its two
# df and p. Student's t and the classic ANOVA are printed for contrast: main
# still runs those. The rank-sum test on the same two groups is printed too:
# two_sample_location_test's non-parametric branch, R 4.6.0's wilcox.test
# (exact, conditional on the ties in these data).
#
# R DEFINITION. Base R stats::t.test (default var.equal = FALSE, Welch) and
# stats::oneway.test(var.equal = FALSE) (Welch 1951); stats::wilcox.test with
# its defaults (exact = NULL, correct = TRUE).
#
# PYTHON PIN. tests/test_the_t_test_is_welch.py and tests/test_the_anova_is_welch.py
# on branch fix/the-t-test-is-welch (t, F, df at 1e-9 absolute; p at 1e-9
# relative).
#
# Run: Rscript --vanilla tests/r/welch_reference.R

show <- function(name, x) cat(sprintf("%-26s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

x <- c(10.1, 9.8, 10.4, 10.0, 9.7, 10.3, 10.2, 9.9, 10.5, 10.1, 9.6, 10.0)
y <- c(14.2, 6.1, 19.8, 11.5, 3.9, 16.7, 12.3, 8.8, 21.4, 9.5, 13.9, 5.2, 17.6, 10.4,
       15.1, 7.3, 18.9, 12.8, 4.6, 14.7, 11.1, 20.3, 8.1, 13.4, 6.8, 16.2, 9.9, 15.8,
       12.0, 10.7)
w <- t.test(x, y)
show("Welch t, df, p", c(w$statistic, w$parameter, w$p.value))
s <- t.test(x, y, var.equal = TRUE)
show("Student t, df, p (main)", c(s$statistic, s$parameter, s$p.value))
r <- wilcox.test(x, y)
show("rank-sum W, p", c(r$statistic, r$p.value))

g1 <- c(5.1, 4.9, 5.3, 5.0, 5.2, 4.8, 5.1, 5.0)
g2 <- c(6.5, 3.2, 8.9, 4.4, 7.7, 2.9, 9.4, 5.8, 6.1, 3.7, 8.2, 4.9, 7.3, 5.5, 6.8)
g3 <- c(5.9, 6.4, 5.6, 6.8, 6.1, 5.7, 6.5, 6.2, 5.8, 6.6, 6.0, 6.3)
v <- c(g1, g2, g3)
g <- factor(rep(c("a", "b", "c"), c(length(g1), length(g2), length(g3))))
o <- oneway.test(v ~ g, var.equal = FALSE)
show("Welch F, df1, df2, p", c(o$statistic, o$parameter, o$p.value))
a <- oneway.test(v ~ g, var.equal = TRUE)
show("classic F, df1, df2, p (main)", c(a$statistic, a$parameter, a$p.value))
cat(R.version.string, "\n")
