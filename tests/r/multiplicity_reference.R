# Multiplicity arithmetic: ml/multiplicity.py expected_by_chance,
# family_wise_error_rate and adjust.
#
# WHAT IT CHECKS. The number of tests expected to reach alpha by chance,
# alpha * n; the family-wise error rate of n independent uncorrected tests,
# 1 - (1 - alpha)^n; and the adjusted p-values (q-values) of the four methods
# the app offers, on one family that includes tied p-values.
#
# R DEFINITION. Base R arithmetic, and stats::p.adjust with methods "BH"
# (Benjamini & Hochberg 1995), "BY" (Benjamini & Yekutieli 2001), "bonferroni"
# and "holm" (Holm 1979), which adjust() reaches through statsmodels'
# multipletests (fdr_bh, fdr_by, bonferroni, holm).
#
# PYTHON PIN. tests/test_importance_and_multiplicity_match_r.py on this branch,
# against main (no fix branch changes this module).
#
# Run: Rscript --vanilla tests/r/multiplicity_reference.R

show <- function(name, x) cat(sprintf("%-28s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

n <- c(1, 5, 20, 3000)
show("expected by chance, 0.05", 0.05 * n)
show("FWER, alpha 0.05", 1 - (1 - 0.05)^n)
show("FWER, alpha 0.01", 1 - (1 - 0.01)^n)

p <- c(0.001, 0.008, 0.039, 0.041, 0.041, 0.042, 0.06, 0.074, 0.205, 0.5)
for (m in c("BH", "BY", "bonferroni", "holm")) show(paste("p.adjust", m), p.adjust(p, m))
show("BH q < 0.05 count", sum(p.adjust(p, "BH") < 0.05))
cat(R.version.string, "\n")
