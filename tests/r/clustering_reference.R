# Clustering statistics: ml/clustering.py seed_stability, sweep_k (permutation
# p-value), target_association, feature_dominance.
#
# WHAT IT CHECKS.
#   1. Seed stability: the mean and minimum adjusted Rand index over every pair
#      of ten labelings (the app scores each pair with scikit-learn's
#      adjusted_rand_score and summarizes them itself).
#   2. The shuffled-baseline p-value at one k: (1 + #{null >= observed}) /
#      (1 + number of nulls), with the null mean and the excess over it.
#   3. Cluster-outcome association. Numeric outcome: Kruskal-Wallis H and p, and
#      eta-squared = between-cluster SS / total SS (the same ratio is
#      feature_dominance's "correlation ratio" for a numeric column). Class
#      outcome: chi-square p and Cramer's V on a 3x3 table (no continuity
#      correction applies), and on a 2x2 table, where V comes from the
#      UNCORRECTED statistic and the p-value keeps Yates' correction.
#
# R DEFINITION.
#   ARI: Hubert & Arabie (1985), J Classif 2:193-218, the definition
#     mclust::adjustedRandIndex implements, written out from table() and
#     choose(); mclust is not installed.
#   Permutation p: the (1 + b) / (1 + m) estimator of Davison & Hinkley (1997,
#     eq. 4.11) and Phipson & Smyth (2010, Stat Appl Genet Mol Biol 9:39).
#   Kruskal-Wallis: base R stats::kruskal.test (tie-corrected).
#   Eta-squared: SS_between / SS_total from the group means (Cohen 1988), as
#     summary(aov()) gives the sums of squares.
#   Chi-square: base R stats::chisq.test; Cramer's V = sqrt(X2 / (n (min(r, c) - 1)))
#     with X2 = chisq.test(correct = FALSE)$statistic, the definition of
#     DescTools::CramerV (default correct = FALSE); DescTools is not installed.
#
# PYTHON PINS.
#   1, 2, 3 (numeric outcome and 3x3 table): tests/test_clustering_statistics_match_r.py
#     on this branch, against main's code.
#   2x2 Cramer's V: tests/test_cramers_v_uses_the_uncorrected_chi_square.py on
#     branch fix/cramers-v-uses-the-uncorrected-chi-square (1e-12); main takes V
#     from the Yates-corrected statistic, the "main" line below.
#
# Run: Rscript --vanilla tests/r/clustering_reference.R

show <- function(name, x) cat(sprintf("%-40s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

ari <- function(a, b) {
  tab <- table(a, b)
  n <- sum(tab)
  sc <- sum(choose(tab, 2))
  sa <- sum(choose(rowSums(tab), 2))
  sb <- sum(choose(colSums(tab), 2))
  e <- sa * sb / choose(n, 2)
  (sc - e) / ((sa + sb) / 2 - e)
}

# 1. Ten labelings of 20 rows, as ten seeds might return them.
L <- list(
  c(0,0,0,0,0,0,0,1,1,1,1,1,1,1,2,2,2,2,2,2),
  c(1,1,1,1,1,1,1,2,2,2,2,2,2,2,0,0,0,0,0,0),
  c(0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2),
  c(2,2,2,2,2,2,2,0,0,0,0,0,0,2,1,1,1,1,1,1),
  c(0,0,0,0,0,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2),
  c(0,0,0,0,0,0,0,1,1,1,1,1,1,1,2,2,2,2,2,2),
  c(1,1,1,0,0,0,0,1,1,2,2,2,2,2,0,0,0,2,2,1),
  c(0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2),
  c(2,2,2,2,2,2,2,1,1,1,1,1,1,1,0,0,0,0,0,0),
  c(0,0,0,0,1,1,1,1,1,1,1,2,2,2,2,2,2,2,0,0)
)
pairs <- combn(length(L), 2)
scores <- apply(pairs, 2, function(ij) ari(L[[ij[1]]], L[[ij[2]]]))
show("pairwise ARI (45)", scores)
show("mean ARI", mean(scores))
show("min ARI", min(scores))

# 2. One k: observed silhouette and eight shuffled-copy silhouettes.
obs <- 0.24
nulls <- c(0.21, 0.25, 0.19, 0.24, 0.22, 0.27, 0.20, 0.23)
show("permutation p", (1 + sum(nulls >= obs)) / (1 + length(nulls)))
show("null mean", mean(nulls))
show("excess over null mean", obs - mean(nulls))

# 3a. Numeric outcome by cluster.
cl <- factor(rep(0:2, each = 5))
yv <- c(3.1, 2.8, 3.5, 2.9, 3.3,  4.0, 3.9, 4.4, 3.5, 4.1,  5.2, 4.8, 3.9, 5.5, 5.0)
kw <- kruskal.test(yv ~ cl)
show("Kruskal-Wallis H, p", c(kw$statistic, kw$p.value))
ss <- summary(aov(yv ~ cl))[[1]][["Sum Sq"]]
show("eta-squared", ss[1] / sum(ss))
show("eta-squared, 3 places", round(ss[1] / sum(ss), 3))

# 3b. Class outcome, 3x3 table: rows = cluster, columns = class.
m3 <- matrix(c(12, 5, 3,  4, 10, 6,  2, 5, 13), 3, byrow = TRUE)
c3 <- chisq.test(m3)
show("3x3 chi-square X2, p", c(c3$statistic, c3$p.value))
show("3x3 Cramer's V", sqrt(c3$statistic / (sum(m3) * (min(dim(m3)) - 1))))

# 3c. 2x2 table.
m2 <- matrix(c(30, 10, 15, 25), 2, byrow = TRUE)
x2 <- chisq.test(m2, correct = FALSE)$statistic
show("2x2 X2 uncorrected", x2)
show("2x2 Cramer's V (uncorrected X2)", sqrt(x2 / sum(m2)))
show("2x2 p (Yates, chisq.test default)", chisq.test(m2)$p.value)
show("2x2 V from Yates X2 (main)", sqrt(chisq.test(m2)$statistic / sum(m2)))
cat(R.version.string, "\n")
