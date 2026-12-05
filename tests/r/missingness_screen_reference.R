# Missingness-outcome screen: ml/eda_actions.py missingness_target_association.
#
# WHAT IT CHECKS. For each column with missing values, whether being missing is
# associated with the outcome, with the per-column test the app chooses, and
# the Benjamini-Hochberg q-values the app computes by hand.
#   Class outcome: the table missing/present x class. A 2x2 table gets Fisher's
#   exact test; a larger one the chi-square test (no continuity correction
#   applies beyond 2x2). Effect: the largest absolute gap in class shares.
#   Numeric outcome: missing vs present means and their difference. The test is
#   Welch's t (fix/the-t-test-is-welch; Student's on main) when Shapiro-Wilk on
#   the whole outcome gives p >= 0.05, otherwise Mann-Whitney.
#   q-values: Benjamini-Hochberg over the columns tested.
#
# R DEFINITION. Base R stats::fisher.test, stats::chisq.test, stats::t.test,
# stats::shapiro.test and stats::p.adjust(method = "BH") (Benjamini & Hochberg
# 1995). The data are built from a deterministic low-discrepancy sequence that
# R and Python evaluate with the same floating-point operations.
#
# PYTHON PINS. tests/test_eda_diagnostics_match_r.py on this branch: the class
# outcome (p, q, class-rate gap) and the numeric outcome's means and
# differences, against main. The numeric outcome's p-values depend on the
# t-test branch (both are printed); its standardized difference is pinned on
# fix/standard-deviations-use-n-minus-1 (sample_sd_reference.R).
#
# Run: Rscript --vanilla tests/r/missingness_screen_reference.R

show <- function(name, x) cat(sprintf("%-34s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

frac <- function(v) v - floor(v)
i <- 0:59
u1 <- frac(i * 0.6180339887498949 + 0.1)
u2 <- frac(i * 0.7548776662466927 + 0.3)
u3 <- frac(i * 0.5698402909980532 + 0.2)
u4 <- frac(i * 0.4142135623730951 + 0.05)
u5 <- frac(i * 0.3247179572447460 + 0.15)
u6 <- frac(i * 0.8191725133961645 + 0.4)

y_bin <- as.integer(u3 < 0.35)
y3 <- ifelse(u4 < 0.3, 0L, ifelse(u4 < 0.65, 1L, 2L))
t <- 40 + 10 * (u1 + u2)

masks <- function(signal) list(
  m1 = (signal & u5 < 0.6) | (!signal & u5 < 0.15),
  m2 = u6 < 0.3,
  m3 = i %% 5 == 0,
  m4 = i %% 5 == 2
)

class_screen <- function(tag, y, M) {
  p <- gap <- numeric(0)
  for (nm in names(M)) {
    tab <- table(M[[nm]], y)
    p[nm] <- if (all(dim(tab) == 2)) fisher.test(tab)$p.value else chisq.test(tab)$p.value
    lv <- sort(unique(y))
    rm <- vapply(lv, function(k) mean(y[M[[nm]]] == k), 0)
    rp <- vapply(lv, function(k) mean(y[!M[[nm]]] == k), 0)
    gap[nm] <- max(abs(rm - rp))
  }
  show(paste(tag, "missing n"), vapply(M, sum, 0))
  show(paste(tag, "p (m1..m4)"), p)
  show(paste(tag, "BH q (m1..m4)"), p.adjust(p, "BH"))
  show(paste(tag, "max class-rate gap"), gap)
}

class_screen("binary", y_bin, masks(y_bin == 1))
class_screen("3-class", y3, masks(y3 == 2))

M <- masks(t > 50)
show("numeric: Shapiro-Wilk p of outcome", shapiro.test(t)$p.value)
show("numeric: missing n", vapply(M, sum, 0))
pw <- ps <- numeric(0)
for (nm in names(M)) {
  a <- t[M[[nm]]]; b <- t[!M[[nm]]]
  show(paste("numeric", nm, "mean missing, present, diff"), c(mean(a), mean(b), mean(a) - mean(b)))
  pw[nm] <- t.test(a, b)$p.value
  ps[nm] <- t.test(a, b, var.equal = TRUE)$p.value
}
show("numeric Welch p (m1..m4)", pw)
show("numeric Welch BH q", p.adjust(pw, "BH"))
show("numeric Student p, main (m1..m4)", ps)
show("numeric Student BH q, main", p.adjust(ps, "BH"))
show("numeric std. difference (sd)", vapply(M, function(m) (mean(t[m]) - mean(t[!m])) / sd(t), 0))
cat(R.version.string, "\n")
