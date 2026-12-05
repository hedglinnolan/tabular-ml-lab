# Table 1: standardized mean differences and the Fisher-or-chi-square rule,
# ml/table_one.py (_smd, _smd_categorical, generate_table1).
#
# WHAT IT CHECKS.
#   Continuous SMD: |mean1 - mean2| / sqrt((var1 + var2) / 2).
#   Categorical SMD: Yang & Dalton (2012), the multivariate form over the
#   levels with the first (reference) level dropped:
#     T = p1 - p2, S[k,k] = (p1k (1 - p1k) + p2k (1 - p2k)) / 2,
#     S[k,l] = -(p1k p1l + p2k p2l) / 2,  SMD = sqrt(T' S^-1 T).
#   Test choice on a 2x2 table: Fisher's exact test when an EXPECTED count is
#   below 5, otherwise the chi-square test (Yates-corrected, as chisq.test).
#
# R DEFINITION. The definitions the package tableone documents for
# ExtractSmd/StdDiff/StdDiffMulti (Yoshida & Bartel, tableone reference
# manual; Yang & Dalton 2012, SAS Global Forum paper 335-2012), written out in
# base R; tableone is not installed. Expected counts, p-values: base R
# chisq.test and fisher.test.
#
# PYTHON PIN. tests/test_table_one_smd_and_fisher_rule.py on branch
# fix/table-one-smd-and-fisher-rule (R_SMD_CONT, R_SMD_CAT3, R_SMD_CAT2 at 1e-12;
# the two p-values at rel 1e-9). main weights the variances by n - 1 (the
# "pooled, main" line), gives categorical rows no SMD, and chooses Fisher by
# the smallest OBSERVED count.
#
# Run: Rscript --vanilla tests/r/table_one_reference.R

show <- function(name, x) cat(sprintf("%-40s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

g1 <- c(5.1, 6.2, 5.8, 7.0, 6.6, 5.5)
g2 <- c(4.2, 5.0, 4.8, 5.9, 4.4, 5.3, 4.9, 5.6, 6.1, 4.7)
show("continuous SMD (tableone)", abs(mean(g1) - mean(g2)) / sqrt((var(g1) + var(g2)) / 2))
pooled <- sqrt(((length(g1) - 1) * var(g1) + (length(g2) - 1) * var(g2)) / (length(g1) + length(g2) - 2))
show("continuous SMD, pooled, main", abs(mean(g1) - mean(g2)) / pooled)

smd_cat <- function(counts1, counts2) {
  p1 <- (counts1 / sum(counts1))[-1]
  p2 <- (counts2 / sum(counts2))[-1]
  T <- p1 - p2
  S <- -(outer(p1, p1) + outer(p2, p2)) / 2
  diag(S) <- (p1 * (1 - p1) + p2 * (1 - p2)) / 2
  sqrt(drop(t(T) %*% solve(S) %*% T))
}
show("categorical SMD, 3 levels", smd_cat(c(10, 5, 5), c(6, 12, 2)))
show("categorical SMD, 2 levels", smd_cat(c(12, 8), c(5, 15)))
p1 <- 8 / 20; p2 <- 15 / 20
show("binary formula, same 2 levels", abs(p1 - p2) / sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2))

# rows = x yes/no, columns = group A/B
m1 <- matrix(c(5, 5, 5, 85), 2, byrow = TRUE)
m2 <- matrix(c(4, 16, 16, 4), 2, byrow = TRUE)
show("[[5,5],[5,85]] expected counts", suppressWarnings(chisq.test(m1))$expected)
show("[[5,5],[5,85]] fisher.test p", fisher.test(m1)$p.value)
show("[[4,16],[16,4]] expected counts", chisq.test(m2)$expected)
show("[[4,16],[16,4]] chisq.test p (Yates)", chisq.test(m2)$p.value)
cat(R.version.string, "\n")
