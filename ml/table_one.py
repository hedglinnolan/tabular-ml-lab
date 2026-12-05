"""
Table 1 Generator: Characteristics of Study Population.

Generates publication-ready descriptive statistics tables stratified by groups,
with proper statistical tests and formatting for journal submission.
"""
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple, Any
from scipy import stats

from ml import multiplicity
from ml.fisher_rxc import MC_REPLICATES, MC_SEED, fisher_exact_rxc
from ml.stats_tests import (
    K_SAMPLE_ANOVA, TWO_SAMPLE_T_TEST, welch_anova, welch_anova_defined, welch_t_test,
)
from dataclasses import dataclass, field


@dataclass
class Table1Config:
    """Configuration for Table 1 generation."""
    grouping_var: Optional[str] = None
    continuous_vars: List[str] = field(default_factory=list)
    categorical_vars: List[str] = field(default_factory=list)
    show_pvalues: bool = True
    # HOW THE FAMILY IS CORRECTED (`AUDIT-010`). A twenty-row baseline table is
    # twenty tests, and printing a raw p beside each is the number a reviewer
    # objects to. `""`/`None` means no correction — and then the column is not
    # shown at all, because an uncorrected p per row IS the anti-pattern, which
    # is the same rule `narrative_engine` applies to the manuscript's count.
    pvalue_correction: str = "fdr_bh"
    show_smd: bool = False
    show_missing: bool = True
    normal_test_alpha: float = 0.05
    use_median_iqr_if_skewed: bool = True
    decimal_places: int = 1


def partition_table1_variables(
    df: pd.DataFrame,
    feature_names: List[str],
    grouping_var: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Split final manuscript predictors into continuous and categorical Table 1 lists.

    Preserves the incoming feature order and excludes the grouping variable.
    """
    available_features = [feature for feature in feature_names if feature in df.columns and feature != grouping_var]
    numeric_set = set(df.select_dtypes(include=[np.number]).columns.tolist())
    continuous = [feature for feature in available_features if feature in numeric_set]
    categorical = [feature for feature in available_features if feature not in numeric_set]
    return continuous, categorical


def generate_feature_table1(
    df: pd.DataFrame,
    feature_names: List[str],
    grouping_var: Optional[str] = None,
    show_pvalues: bool = True,
    show_smd: bool = False,
    show_missing: bool = True,
    decimal_places: int = 1,
) -> Tuple[pd.DataFrame, Dict[str, Any], Table1Config]:
    """Generate a manuscript Table 1 for a specific finalized feature set."""
    continuous_vars, categorical_vars = partition_table1_variables(
        df,
        feature_names,
        grouping_var=grouping_var,
    )
    config = Table1Config(
        grouping_var=grouping_var,
        continuous_vars=continuous_vars,
        categorical_vars=categorical_vars,
        show_pvalues=show_pvalues,
        show_smd=show_smd,
        show_missing=show_missing,
        decimal_places=decimal_places,
    )
    table_df, metadata = generate_table1(df, config)
    return table_df, metadata, config


def _is_normal(series: pd.Series, alpha: float = 0.05) -> bool:
    """Normal by the app's one rule (`ml.stats_tests.normality_check`).

    Shapiro–Wilk up to 5,000 values, D'Agostino–Pearson above; fewer than 8
    values is not evidence of normality.
    """
    clean = series.dropna()
    if len(clean) < 8:
        return False
    try:
        from ml.stats_tests import normality_check
        _, p, _ = normality_check(clean.to_numpy(dtype=float))
        return bool(p > alpha)
    except Exception:
        return False


def _smd(group1: pd.Series, group2: pd.Series) -> float:
    """Standardized mean difference of a continuous variable, as R's tableone.

    |m1 - m2| / sqrt((s1^2 + s2^2) / 2): the two group variances averaged
    without weighting by group size (Austin 2009), so the value does not
    depend on how unequal the groups are.
    """
    g1 = group1.dropna()
    g2 = group2.dropna()
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return float('nan')
    m1, m2 = g1.mean(), g2.mean()
    s1, s2 = g1.std(), g2.std()
    pooled_std = np.sqrt((s1**2 + s2**2) / 2.0)
    if pooled_std == 0:
        return 0.0
    return abs(m1 - m2) / pooled_std


def _smd_categorical(group1: pd.Series, group2: pd.Series) -> float:
    """Standardized difference of a categorical variable (Yang & Dalton 2012).

    With p1, p2 the category proportions among observed values, the first
    category dropped as reference: T = p1 - p2 and S the average of the two
    multinomial covariance matrices, S_kk = (p1k(1-p1k) + p2k(1-p2k)) / 2,
    S_kl = -(p1k p1l + p2k p2l) / 2. SMD = sqrt(T' S^-1 T), with a
    generalized inverse as R's tableone uses. For two categories this is
    |p1 - p2| / sqrt((p1(1-p1) + p2(1-p2)) / 2).
    """
    g1 = group1.dropna()
    g2 = group2.dropna()
    if len(g1) == 0 or len(g2) == 0:
        return float('nan')
    levels = sorted(set(g1.unique()) | set(g2.unique()), key=str)
    if len(levels) < 2:
        return float('nan')
    p1 = np.array([(g1 == lv).mean() for lv in levels])[1:]
    p2 = np.array([(g2 == lv).mean() for lv in levels])[1:]
    t = p1 - p2
    s = -(np.outer(p1, p1) + np.outer(p2, p2)) / 2.0
    np.fill_diagonal(s, (p1 * (1 - p1) + p2 * (1 - p2)) / 2.0)
    value = float(t @ np.linalg.pinv(s) @ t)
    return float(np.sqrt(max(value, 0.0)))


#: How Table 1 chooses its categorical test, and what its SMD is. Shown beside
#: the list of tests used, so the rule is not left for the reader to infer.
CATEGORICAL_TEST_RULE = (
    "Categorical variables: Fisher's exact test for any table with an expected "
    "count below 5, exact for every table size (as R's fisher.test); otherwise "
    "Pearson's chi-square test, with Yates' continuity correction on a 2×2 "
    "table (as R's chisq.test)."
)
#: Added to the rule only when a table was too large for the exact algorithm.
MONTE_CARLO_RULE = (
    f"A Fisher p-value marked Monte Carlo was too costly to compute exactly; it "
    f"is R's simulated p-value (fisher.test with simulate.p.value = TRUE) from "
    f"B = {MC_REPLICATES:,} random tables with the same margins, seed {MC_SEED}."
)
CONTINUOUS_NORMALITY_RULE = (
    "Continuous variables count as normal when Shapiro–Wilk (up to 5,000 values) "
    "or D'Agostino–Pearson (above 5,000 values) gives p > 0.05 on every value; "
    "fewer than 8 values counts as not normal. A normal column is summarized as "
    "mean ± SD, any other as median [IQR], and the parametric test is used only "
    "when every group is normal."
)
SMD_RULE = (
    "SMD: for continuous variables |m1 − m2| / sqrt((s1² + s2²) / 2); for "
    "categorical variables the multivariate standardized difference of Yang "
    "and Dalton (2012), on observed values."
)


def _format_pvalue(p: float) -> str:
    """Format p-value for a Table 1 cell (journal convention: three decimals)."""
    if p is None or np.isnan(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    elif p < 0.01:
        return f"{p:.3f}"
    else:
        return f"{p:.2f}"


def format_pvalue(p: Any, decimals: int = 4) -> str:
    """Render a p-value with a floor instead of rounding it to zero.

    `DRIVE8-32`. `f"{p:.4f}"` prints **0.0000** for anything below 5e-5, which
    is not a p-value a journal accepts and is not a number: it asserts p = 0.
    The floor is the smallest value the chosen precision can represent, stated
    as an inequality. Every p-value surface — the hypothesis-testing results
    blocks, the export page and the LaTeX Methods — renders through here so the
    same quantity does not read three ways in one manuscript.
    """
    try:
        value = float(p)
    except (TypeError, ValueError):
        return "—"
    if np.isnan(value):
        return "—"
    floor = 10.0 ** (-decimals)
    if value < floor:
        return f"< {floor:.{decimals}f}"
    return f"{value:.{decimals}f}"


def _continuous_row(series: pd.Series, is_normal: bool, dp: int) -> str:
    """Format a continuous variable summary."""
    clean = series.dropna()
    if len(clean) == 0:
        return "—"
    if is_normal:
        return f"{clean.mean():.{dp}f} ± {clean.std():.{dp}f}"
    else:
        q25, q50, q75 = clean.quantile([0.25, 0.5, 0.75])
        return f"{q50:.{dp}f} [{q25:.{dp}f}, {q75:.{dp}f}]"


#: Stated once per table rather than per cell, and rendered by every surface
#: that shows Table 1. `DRIVE8-28`.
DENOMINATOR_NOTE = (
    "Each percentage carries its own denominator: category rows are of the "
    "values observed for that variable, and the Missing row is of all rows in "
    "the column. The two are different denominators and are not additive."
)


def _categorical_row(series: pd.Series, category: Any) -> str:
    """Format a categorical variable count and percentage, with its denominator.

    `DRIVE8-28`. The percentage is of the OBSERVED values, and the Missing row
    below it is of all rows, so one variable block read
    *"False 1001 (21.6%) · True 3644 (78.4%) · Missing 17204 (78.7%)"* —
    percentages summing to 178% with nothing on screen saying why. Neither
    number was wrong; the denominators were unstated and different. Each cell
    now carries the denominator it was computed over.
    """
    clean = series.dropna()
    n_observed = len(clean)
    n = (clean == category).sum()
    pct = n / n_observed * 100 if n_observed > 0 else 0
    return f"{n}/{n_observed} ({pct:.1f}%)"


def _missing_row(series: pd.Series) -> str:
    """Format a missing-count cell over the column's full row count."""
    n_all = len(series)
    n_miss = int(series.isna().sum())
    pct = n_miss / n_all * 100 if n_all > 0 else 0
    return f"{n_miss}/{n_all} ({pct:.1f}%)"


def generate_table1(
    df: pd.DataFrame,
    config: Table1Config,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate Table 1: Characteristics of Study Population.

    Args:
        df: Input DataFrame
        config: Table1Config with variable lists and options

    Returns:
        (table_df, metadata) where table_df is the formatted table
        and metadata contains test info and raw statistics
    """
    metadata = {"tests_used": {}, "normality": {}, "raw_stats": {},
                "denominator_note": DENOMINATOR_NOTE}
    # `AUDIT-010`. Every p the table computes, collected and corrected across
    # the family once every row exists — `ml/multiplicity.py`, the same
    # `statsmodels.multipletests` `ml/feature_selection.py` already calls.
    raw_p: List[Dict[str, Any]] = []

    if config.grouping_var and config.grouping_var in df.columns:
        groups = df[config.grouping_var].dropna().unique()
        groups = sorted(groups, key=str)
    else:
        groups = None

    rows = []
    row_labels = []
    col_headers = []

    # Build column headers
    n_total = len(df)
    withhold_p = bool(config.show_pvalues and not config.pvalue_correction)
    if groups is not None:
        col_headers = [f"Overall (N={n_total})"]
        for g in groups:
            n_g = (df[config.grouping_var] == g).sum()
            col_headers.append(f"{g} (n={n_g})")
        if config.show_pvalues and config.pvalue_correction:
            col_headers.append(
                "Q-value (" + multiplicity.method_label(config.pvalue_correction) + ")")
        elif config.show_pvalues:
            # No correction, so no column. The reason is recorded rather than
            # the column being silently absent.
            metadata["pvalues_withheld"] = (
                "No multiple-comparison correction was configured, so the "
                "per-row p-values are not shown: across the rows of a baseline "
                "table they are not interpretable as a set of results. Set "
                "`pvalue_correction` to report q-values instead.")
        if config.show_smd and len(groups) == 2:
            col_headers.append("SMD")
    else:
        col_headers = [f"Overall (N={n_total})"]

    # Continuous variables
    for var in config.continuous_vars:
        if var not in df.columns:
            continue

        series = df[var]
        is_norm = _is_normal(series, config.normal_test_alpha)
        use_median = config.use_median_iqr_if_skewed and not is_norm
        metadata["normality"][var] = is_norm

        label = var
        if use_median:
            label += ", median [IQR]"
        else:
            label += ", mean ± SD"

        row = [_continuous_row(series, not use_median, config.decimal_places)]

        if groups is not None:
            group_series = []
            for g in groups:
                gs = df.loc[df[config.grouping_var] == g, var]
                group_series.append(gs)
                row.append(_continuous_row(gs, not use_median, config.decimal_places))

            # Statistical test
            if config.show_pvalues and not withhold_p:
                clean_groups = [gs.dropna() for gs in group_series if len(gs.dropna()) > 0]
                if len(clean_groups) >= 2:
                    if len(clean_groups) == 2:
                        if all(_is_normal(cg) for cg in clean_groups):
                            stat, _df, p = welch_t_test(clean_groups[0], clean_groups[1])
                            test_name = TWO_SAMPLE_T_TEST
                        else:
                            # R 4.6.0's wilcox.test: W, exact (conditional
                            # on ties) when both groups have fewer than 50
                            # values, else the continuity-corrected normal
                            # approximation; the label says which.
                            from ml.stats_tests import wilcoxon_rank_sum_test
                            _rs = wilcoxon_rank_sum_test(clean_groups[0], clean_groups[1])
                            stat, p = _rs.statistic, _rs.p_value
                            test_name = _rs.label
                    else:
                        if all(_is_normal(cg) for cg in clean_groups):
                            # Welch's ANOVA; undefined when a group has no
                            # spread, and then reported as no p rather than one.
                            if welch_anova_defined(clean_groups):
                                stat, _df1, _df2, p = welch_anova(clean_groups)
                            else:
                                stat, p = float("nan"), float("nan")
                            test_name = K_SAMPLE_ANOVA
                        else:
                            stat, p = stats.kruskal(*clean_groups)
                            test_name = "Kruskal-Wallis"
                    # COLLECTED, NOT FORMATTED. The correction is a property
                    # of the family, and the family is not complete until the
                    # last row is built.
                    raw_p.append({"var": var, "p": float(p),
                                  "row": len(rows), "col": len(row)})
                    row.append("")
                    metadata["tests_used"][var] = test_name
                else:
                    row.append("—")

            # SMD (only for 2 groups)
            if config.show_smd and len(groups) == 2:
                smd_val = _smd(group_series[0], group_series[1])
                row.append(f"{smd_val:.3f}" if not np.isnan(smd_val) else "—")

        row_labels.append(label)
        rows.append(row)

        # Missing count
        if config.show_missing and series.isna().sum() > 0:
            miss_row = [_missing_row(series)]
            if groups is not None:
                for g in groups:
                    gs = df.loc[df[config.grouping_var] == g, var]
                    miss_row.append(_missing_row(gs))
                if config.show_pvalues:
                    miss_row.append("")
                if config.show_smd and len(groups) == 2:
                    miss_row.append("")
            row_labels.append("  Missing, n/N (%)")
            rows.append(miss_row)

    # Categorical variables
    for var in config.categorical_vars:
        if var not in df.columns:
            continue

        series = df[var]
        categories = sorted(series.dropna().unique(), key=str)

        # Variable header row. The label names the denominator the category
        # rows beneath it use — "observed" is the non-missing count, which the
        # Missing row does NOT share (`DRIVE8-28`).
        header_row = [""] * len(col_headers)
        row_labels.append(f"{var}, n/observed (%)")
        rows.append(header_row)

        for cat in categories:
            row = [_categorical_row(series, cat)]

            if groups is not None:
                group_series = []
                for g in groups:
                    gs = df.loc[df[config.grouping_var] == g, var]
                    group_series.append(gs)
                    row.append(_categorical_row(gs, cat))

            row_labels.append(f"  {cat}")
            rows.append(row)

        header_idx = len(rows) - len(categories) - 1

        # SMD on the variable's header row (only for 2 groups)
        if groups is not None and config.show_smd and len(groups) == 2:
            smd_val = _smd_categorical(
                df.loc[df[config.grouping_var] == groups[0], var],
                df.loc[df[config.grouping_var] == groups[1], var])
            rows[header_idx][len(col_headers) - 1] = (
                f"{smd_val:.3f}" if not np.isnan(smd_val) else "—")

        # P-value for categorical (chi-square or Fisher's exact)
        if groups is not None and config.show_pvalues and not withhold_p:
            contingency = pd.crosstab(df[var].dropna(), df[config.grouping_var].dropna())
            try:
                if contingency.shape[0] < 2 or contingency.shape[1] < 2:
                    raise ValueError("a contingency table needs two rows and two columns")
                chi2, p, dof, expected = stats.chi2_contingency(contingency)
                test_name = "Chi-square"
                # Fisher's exact when any EXPECTED count is below 5 (Cochran's
                # rule, as R's chisq.test warns), not the observed count, and
                # for every table size: a 3×4 table with an expected count of
                # 1 is no better served by the chi-square approximation than a
                # 2×2 one. SciPy is exact only for 2×2; larger tables use the
                # network algorithm (`ml/fisher_rxc.py`), as R's fisher.test.
                if np.min(expected) < 5:
                    if contingency.shape == (2, 2):
                        _, p = stats.fisher_exact(contingency.values)
                        test_name = "Fisher's exact"
                    else:
                        _fisher = fisher_exact_rxc(contingency.values)
                        p = _fisher.p_value
                        test_name = _fisher.label
                # Attach p-value to the header row
                p_col_idx = len(col_headers) - 1
                if config.show_smd and len(groups) == 2:
                    p_col_idx -= 1
                rows[header_idx][p_col_idx] = ""
                raw_p.append({"var": var, "p": float(p),
                              "row": header_idx, "col": p_col_idx})
                metadata["tests_used"][var] = test_name
            except Exception:
                pass

        # Missing
        if config.show_missing and series.isna().sum() > 0:
            miss_row = [_missing_row(series)]
            if groups is not None:
                for g in groups:
                    gs = df.loc[df[config.grouping_var] == g, var]
                    miss_row.append(_missing_row(gs))
                if config.show_pvalues:
                    miss_row.append("")
                if config.show_smd and len(groups) == 2:
                    miss_row.append("")
            row_labels.append("  Missing, n/N (%)")
            rows.append(miss_row)

    # Build DataFrame
    # ── the family, corrected once ────────────────────────────────────────
    if raw_p and config.show_pvalues and config.pvalue_correction:
        summary = multiplicity.adjust(
            [{"test_name": r["var"], "p_value": r["p"]} for r in raw_p],
            method=config.pvalue_correction)
        for cell, adjusted in zip(raw_p, summary["tests"]):
            q = adjusted.get("q_value")
            if 0 <= cell["row"] < len(rows) and cell["col"] < len(rows[cell["row"]]):
                rows[cell["row"]][cell["col"]] = (
                    _format_pvalue(q) if q is not None else "—")
            metadata.setdefault("q_values", {})[cell["var"]] = q
            metadata.setdefault("raw_p_values", {})[cell["var"]] = cell["p"]
        metadata["pvalue_correction"] = config.pvalue_correction
        metadata["pvalue_correction_label"] = multiplicity.method_label(
            config.pvalue_correction)
        metadata["n_tests_corrected"] = summary["n_adjusted"]
    elif raw_p:
        # Computed and deliberately not shown; the numbers stay in the metadata
        # so nothing is lost, and the table does not print them as results.
        for cell in raw_p:
            metadata.setdefault("raw_p_values", {})[cell["var"]] = cell["p"]

    rule_parts = []
    _tests = list(metadata["tests_used"].values())
    if config.continuous_vars:
        rule_parts.append(CONTINUOUS_NORMALITY_RULE)
    if any(t == "Chi-square" or t.startswith("Fisher's exact") for t in _tests):
        rule_parts.append(CATEGORICAL_TEST_RULE)
    if any("Monte Carlo" in t for t in _tests):
        rule_parts.append(MONTE_CARLO_RULE)
    if groups is not None and config.show_smd and len(groups) == 2:
        rule_parts.append(SMD_RULE)
    if rule_parts:
        metadata["test_rule_note"] = " ".join(rule_parts)

    table_df = pd.DataFrame(rows, columns=col_headers, index=row_labels)
    table_df.index.name = "Characteristic"

    return table_df, metadata


def table1_test_notes(metadata: Optional[Dict[str, Any]]) -> List[str]:
    """The table's footnotes: the test behind each p-value, then the rules.

    The on-page captions list the tests, but an exported table travels
    without the page, so the LaTeX carries the same notes. Plain text, with
    the symbols pdfLaTeX's utf8 input cannot set (−, ×, ²) spelled in ASCII;
    the caller escapes LaTeX's special characters.
    """
    metadata = metadata or {}
    notes: List[str] = []
    tests = metadata.get("tests_used") or {}
    if tests:
        what = ("q-value (before adjustment)" if metadata.get("pvalue_correction")
                else "p-value")
        notes.append(f"Test behind each {what}: "
                     + "; ".join(f"{var}, {test}" for var, test in tests.items()) + ".")
    if metadata.get("test_rule_note"):
        notes.append(str(metadata["test_rule_note"]))
    return [n.replace("−", "-").replace("×", "x").replace("²", "^2").replace("±", "+/-")
            for n in notes]


def table1_to_csv(table_df: pd.DataFrame) -> str:
    """Table 1 as CSV, with its row labels.

    The characteristics ("age, mean ± SD", "sex, n (%)") are the frame's
    index. Written with `index=False` the CSV kept the numbers and lost every
    label, so no row said what it described.
    """
    if table_df is None or table_df.empty:
        return ""
    return table_df.to_csv(index=True,
                           index_label=table_df.index.name or "Characteristic")


def table1_to_latex(table_df: pd.DataFrame, caption: str = "Characteristics of study population",
                    notes: Optional[List[str]] = None) -> str:
    """Export Table 1 to LaTeX format with width containment.

    `notes` (see `table1_test_notes`) are set under the table.
    """
    if table_df is None or table_df.empty:
        return ""
    
    n_cols = len(table_df.columns)
    is_wide = n_cols > 4
    
    # Build LaTeX manually for better control over formatting
    # Use p{4cm} for first column (Characteristic/index) to allow wrapping
    col_spec = "p{4cm}" + "c" * n_cols
    
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(r"\label{tab:table1}")
    
    # Width containment: wrap in adjustbox
    lines.append(r"\begin{adjustbox}{max width=\textwidth}")
    
    # Use smaller font for wide tables
    if is_wide:
        lines.append(r"\small")
    
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    
    # Header
    index_name = table_df.index.name if table_df.index.name else "Characteristic"
    header = index_name + " & " + " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in table_df.columns) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    
    # Rows
    for idx, row in table_df.iterrows():
        idx_str = str(idx).replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$")
        cells = [idx_str]
        for val in row.values:
            val_str = str(val) if val and val != "" else "—"
            val_str = val_str.replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$")
            cells.append(val_str)
        lines.append(" & ".join(cells) + r" \\")
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    clean_notes = [str(n).strip() for n in (notes or []) if str(n).strip()]
    if clean_notes:
        lines.append(r"\begin{flushleft}")
        lines.append(r"\footnotesize")
        for note in clean_notes:
            for char, latex in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                                ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                                ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                                ("^", r"\textasciicircum{}"), ("<", r"\textless{}"),
                                (">", r"\textgreater{}"), ("|", r"\textbar{}")):
                note = note.replace(char, latex)
            lines.append(note + r" \\")
        lines.append(r"\end{flushleft}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def table1_to_csv(table_df: pd.DataFrame) -> str:
    """Export Table 1 to CSV."""
    return table_df.to_csv()
