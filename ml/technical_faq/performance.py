"""Technical FAQ: the performance numbers on Train & Compare and Report Export."""
from __future__ import annotations

import math

from ml.technical_faq.model import EVENT_CLASS, F, S, T, Convention, Entry, Example, TableRow, Value

SKL = "scikit-learn 1.9.0"

REGRESSION_METRICS = Entry(
    anchor="regression-metrics",
    title="Regression metrics: RMSE, MAE, R² and median absolute error",
    group="performance",
    summary="How far the predictions fall from the observed outcome, in the outcome's own unit (RMSE, MAE, median absolute error) and as a share of its variance ($R^2$).",
    surfaces=("Train & Compare", "Report Export", "Sensitivity Analysis"),
    kind="library",
    formula=(
        F(r"e_i = y_i - \hat y_i", "observed minus predicted"),
        F(r"\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert e_i\rvert \qquad "
          r"\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} e_i^2} \qquad "
          r"\mathrm{MedAE} = \operatorname{median}_i \lvert e_i\rvert"),
        F(r"R^2 = 1 - \frac{\sum_i e_i^2}{\sum_i (y_i - \bar y)^2}",
          r"$\bar y$ is the mean of the rows being scored"),
    ),
    implementation=(
        "`ml/eval.py` `calculate_regression_metrics(y_true, y_pred)` calls "
        "`sklearn.metrics.mean_absolute_error`, `numpy.sqrt(mean_squared_error(...))` and "
        "`r2_score` with their defaults (no sample weights, `multioutput='uniform_average'`), "
        "and `numpy.median(numpy.abs(y_true − y_pred))`. Pairs with a non-finite prediction "
        "are dropped first and the drop is reported beside the metrics "
        "(`regression_scoring_disclosure`).\n\n"
        "In cross-validation the same function scores each fold's held-out rows, and the "
        "table shows the mean over folds (see *Cross-validation summaries*)."),
    meaning=(
        "RMSE and MAE are in the outcome's unit. An MAE of 12 mg/dL means the average miss "
        "is 12 mg/dL. RMSE squares the misses before averaging, so a few large misses pull it "
        "up: RMSE $\\ge$ MAE always, and a big gap between them says a few rows are missed badly. $R^2$ is the share of the "
        "outcome's variance in these rows that the predictions account for. It can be "
        "negative: then the model does worse than predicting the mean of these rows. "
        "$R^2$ uses the mean of the rows being scored, not the training mean."),
    verification=(
        "`tests/r/library_metrics_reference.R` computes the four numbers in base R and "
        "`tests/test_library_metrics_match_r.py` pins them (largest difference 0). The "
        "worked example below is held to R the same way."),
    rows=(TableRow("calculate_regression_metrics (mean_absolute_error, mean_squared_error, r2_score; numpy.median)",
                   SKL + "; NumPy",
                   "R 4.6.0 base-R formulas (tests/r/library_metrics_reference.R), pinned in tests/test_library_metrics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/library_metrics_reference.R",),
    pytests=("tests/test_library_metrics_match_r.py",),
    conventions=(
        Convention("$R^2$ reference mean",
                   "$R^2$ here is $1 - \\mathrm{SSE}/\\mathrm{SST}$ with SST about the mean of the scored rows, as "
                   "`r2_score` and R's `1 - sum(e^2)/sum((y - mean(y))^2)`. Some papers report "
                   "the squared correlation between $y$ and $\\hat y$ instead; that is never negative "
                   "and ignores bias, so it is a different number."),
        Convention("Mean of fold RMSEs",
                   "The cross-validated RMSE is the mean of the per-fold RMSEs, not the square "
                   "root of the mean fold MSE. The two differ when folds differ; the caption "
                   "under the table says which one is shown."),
    ),
    references=("scikit-learn User Guide, section 3.4 'Metrics and scoring: regression metrics'.",),
    example=Example(
        data=(T(("$i$", "$y_i$", r"$\hat y_i$"), (1, 3, 2.5), (2, 5, 5), (3, 2, 3), (4, 7, 8)),),
        code=(
            "import numpy as np\n"
            "from ml.eval import calculate_regression_metrics\n"
            "y = np.array([3, 5, 2, 7.0])\n"
            "yhat = np.array([2.5, 5, 3, 8.0])\n"
            "result = calculate_regression_metrics(y, yhat)"),
        steps=(
            S("Errors", r"e = y - \hat y = (0.5,\ 0,\ -1,\ -1)"),
            S("MAE", r"\tfrac{1}{4}(0.5 + 0 + 1 + 1) = 0.625"),
            S("RMSE", r"\sqrt{\tfrac{1}{4}(0.25 + 0 + 1 + 1)} = \sqrt{0.5625} = 0.75"),
            S("Median absolute error: the middle of $(0,\\ 0.5,\\ 1,\\ 1)$", r"\tfrac{1}{2}(0.5 + 1) = 0.75"),
            S("Total sum of squares, with $\\bar y = 4.25$", r"1.5625 + 0.5625 + 5.0625 + 7.5625 = 14.75"),
            S("$R^2$", r"1 - \tfrac{2.25}{14.75} = 0.847458"),
        ),
        r_code=(
            "y <- c(3, 5, 2, 7); p <- c(2.5, 5, 3, 8); e <- y - p\n"
            "c(MAE = mean(abs(e)), RMSE = sqrt(mean(e^2)), R2 = 1 - sum(e^2) / sum((y - mean(y))^2), MedianAE = median(abs(e)))"),
        values=(
            Value("MAE", "MAE", 2.5 / 4),
            Value("RMSE", "RMSE", math.sqrt(2.25 / 4)),
            Value("R2", "$R^2$", 1 - 2.25 / 14.75),
            Value("MedianAE", "Median absolute error", (0.5 + 1) / 2),
        ),
    ),
)

ACCURACY_LOG_LOSS = Entry(
    anchor="accuracy-and-log-loss",
    title="Accuracy and log loss",
    group="performance",
    summary="Accuracy is the share of rows given the right class; log loss scores the predicted probabilities themselves, and punishes a confident wrong answer hard.",
    surfaces=("Train & Compare", "Report Export", "Sensitivity Analysis"),
    kind="library",
    formula=(
        F(r"\text{Accuracy} = \frac{1}{n}\sum_{i=1}^{n} \mathbf{1}[\hat y_i = y_i]"),
        F(r"\text{Log loss} = -\frac{1}{n}\sum_{i=1}^{n} \log p_i(y_i)",
          "$p_i(y_i)$ is the predicted probability of the class observed in row $i$"),
        F(r"\hat y_i = \text{event} \iff p_i \ge 0.5",
          "how out-of-fold labels are read for two classes; otherwise the most probable class"),
    ),
    implementation=(
        "`ml/eval.py` `calculate_classification_metrics` calls `sklearn.metrics.accuracy_score"
        "(y_true, y_pred)` (defaults) and `log_loss(y_true, y_proba, labels=...)`, with `labels` "
        "set to the model's classes so a test set that lacks one class is still scored. "
        "On out-of-fold rows and on the test set the labels are read at a probability of 0.5 "
        "(`ml/eval.py` `_threshold_labels`; on the test set through `utils/paper_marks.py` "
        "`open_test_set`), and the caption and the table header say so. Only a model without "
        "probabilities is scored on its own `predict`."),
    meaning=(
        "Accuracy depends on the class balance: with 90% non-events, predicting 'no event' "
        "for everyone scores 0.90. Read it beside the share of the largest class. Log loss "
        "is 0 for perfect, certain predictions; predicting 50% for every row of a two-class "
        "outcome gives $\\log 2 = 0.693$. Lower is better. A single row predicted at 1% that "
        "turns out to be an event adds $-\\log(0.01)/n = 4.6/n$ to it."),
    verification=(
        "`tests/r/library_metrics_reference.R` (accuracy, log loss, and log loss with a class "
        "absent from the test rows), pinned by `tests/test_library_metrics_match_r.py` and "
        "`tests/test_log_loss_knows_its_classes.py`."),
    rows=(TableRow("calculate_classification_metrics (accuracy_score, log_loss)", SKL,
                   "R 4.6.0 base-R formulas (tests/r/library_metrics_reference.R), pinned in tests/test_library_metrics_match_r.py and tests/test_log_loss_knows_its_classes.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/library_metrics_reference.R",),
    pytests=("tests/test_library_metrics_match_r.py", "tests/test_log_loss_knows_its_classes.py"),
    conventions=(
        Convention("Natural logarithm",
                   "Log loss uses the natural log, as scikit-learn and most R packages do. "
                   "Some texts use log base 2 (bits); divide by $\\ln 2 = 0.693$ to convert."),
    ),
    references=("scikit-learn User Guide, section 3.4 'Classification metrics: accuracy score, log loss'.",),
    example=Example(
        data=(T(("$i$", "$y_i$", r"$\hat y_i$", r"$p_i = \Pr(y = 1)$"),
                (1, 0, 0, 0.1), (2, 0, 1, 0.6), (3, 1, 1, 0.7), (4, 1, 0, 0.4), (5, 1, 1, 0.9)),),
        code=(
            "import numpy as np\n"
            "from ml.eval import calculate_classification_metrics\n"
            "y = np.array([0, 0, 1, 1, 1])\n"
            "pred = np.array([0, 1, 1, 0, 1])\n"
            "p1 = np.array([0.1, 0.6, 0.7, 0.4, 0.9])\n"
            "m = calculate_classification_metrics(y, pred, np.column_stack([1 - p1, p1]))\n"
            "result = {'Accuracy': m['Accuracy'], 'LogLoss': m['LogLoss']}"),
        steps=(
            S("Rows 1, 3 and 5 are right", r"\text{Accuracy} = \tfrac{3}{5} = 0.6"),
            S("Probability given to the observed class", r"(0.9,\ 0.4,\ 0.7,\ 0.4,\ 0.9)"),
            S("Log loss", r"-\tfrac{1}{5}\,(\ln 0.9 + \ln 0.4 + \ln 0.7 + \ln 0.4 + \ln 0.9) = 0.479995"),
        ),
        r_code=(
            "y <- c(0, 0, 1, 1, 1); pred <- c(0, 1, 1, 0, 1); p1 <- c(0.1, 0.6, 0.7, 0.4, 0.9)\n"
            "c(Accuracy = mean(pred == y), LogLoss = -mean(log(ifelse(y == 1, p1, 1 - p1))))"),
        values=(
            Value("Accuracy", "Accuracy", 3 / 5),
            Value("LogLoss", "Log loss",
                  -(math.log(0.9) + math.log(0.4) + math.log(0.7) + math.log(0.4) + math.log(0.9)) / 5),
        ),
    ),
)

F1_SCORE = Entry(
    anchor="f1-score",
    title="F1: the event class's F1, or macro F1 for three or more classes",
    group="performance",
    summary="For a two-class outcome, F1 is the harmonic mean of precision and recall for the event class the header names; for three or more classes it is the unweighted mean of the classes' F1.",
    surfaces=("Train & Compare", "Report Export", "Sensitivity Analysis",
              "Upload & Audit (where the event is chosen)"),
    kind="library",
    formula=(
        F(r"\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN}",
          "for the event class"),
        F(r"F_1 = \frac{2\,\text{precision}\cdot\text{recall}}{\text{precision} + \text{recall}} = \frac{2\,TP}{2\,TP + FP + FN}"),
        F(r"F_1^{\text{macro}} = \frac{1}{K}\sum_{k=1}^{K} F_{1,k}",
          "three or more classes: each class in turn as the positive one"),
    ),
    implementation=(
        "`ml/eval.py` `f1_metric(y_true, y_pred, classes)` calls `sklearn.metrics.f1_score` "
        "with `average='binary'`, `pos_label=1` (the event) and `zero_division=0` for two "
        "classes, and `average='macro'` for more. `classes` are the outcome's classes, so a "
        "bootstrap resample or small test set with no event row is still scored on the event "
        "class. The column header names the event, for example *F1 (event: obese)* "
        "(`f1_label`). " + EVENT_CLASS + "\n\n"
        "The same choice sets the precision and recall in the confusion-matrix summary, whose "
        "rows and columns carry the outcome's own class names, and the Methods text, which "
        "says: *The event class of <outcome> was obese; F1, precision, recall, average "
        "precision and calibration are reported for that class.* (`ml/event_class.py` "
        "`event_sentence`)."),
    meaning=(
        "F1 answers: among the rows the model calls events, and among the real events, how "
        "well does it do? It ignores true negatives, so it does not reward a model for the "
        "easy 'no event' rows. It depends on the threshold that turns probabilities into "
        "classes (0.5, on out-of-fold rows and on the test set, stated in the caption and the "
        "header). It is not symmetric: the "
        "F1 of the other class is a different number."),
    verification=(
        "`tests/r/library_metrics_reference.R` computes $2TP/(2TP+FP+FN)$ and the macro mean "
        "in base R; `tests/test_library_metrics_match_r.py` and "
        "`tests/test_f1_means_the_positive_class.py` pin them."),
    rows=(TableRow("f1_metric (f1_score, average='binary' with pos_label, or 'macro')", SKL,
                   "R 4.6.0 base-R 2TP/(2TP+FP+FN) and macro mean (tests/r/library_metrics_reference.R), pinned in tests/test_library_metrics_match_r.py, tests/test_f1_means_the_positive_class.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/library_metrics_reference.R",),
    pytests=("tests/test_library_metrics_match_r.py", "tests/test_f1_means_the_positive_class.py",
             "tests/test_the_event_class_is_chosen_at_upload.py"),
    conventions=(
        Convention("Positive-class F1 versus weighted or micro F1",
                   "scikit-learn also offers `average='weighted'` (each class's F1 weighted by "
                   "its share of rows) and `average='micro'` (which equals accuracy for one "
                   "label per row). For a two-class outcome both mix in the F1 of the "
                   "non-event class, so with a 90/10 split they are mostly the majority "
                   "class's score. The app reports the event class's F1, the number a reader "
                   "means by F1 for a binary outcome. In the example below the weighted F1 "
                   "would be 0.8 against the event-class F1 of 0.75."),
        Convention("Which class other tools take as the event",
                   "scikit-learn's default `pos_label=1` is the event, because the app encodes "
                   "the event as 1. R's `caret::confusionMatrix` takes the first factor level as "
                   "the positive class, and `yardstick` uses `event_level = 'first'` by default. "
                   "For an outcome coded 0/1 they report class 0's F1, and for text labels the "
                   "class that sorts first, unless told otherwise (`positive = '1'`, "
                   "`event_level = 'second'`). Name the event explicitly when reproducing the "
                   "app's numbers in R. In the example below, *control* as the event would give "
                   "0.833 instead of 0.75."),
    ),
    references=("Van Rijsbergen CJ. Information Retrieval, 2nd ed. 1979 (the F measure).",
                "scikit-learn User Guide, section 3.4 'Precision, recall and F-measures'."),
    example=Example(
        data=(T(("", "called case", "called control"), ("observed case (4 rows)", 3, 1),
                ("observed control (6 rows)", 1, 5),
                caption="Ten rows; the app suggests *case*, the less frequent class, as the event"),),
        code=(
            "import numpy as np\n"
            "from sklearn.metrics import f1_score\n"
            "from ml.eval import f1_metric\n"
            "from ml.event_class import EventEncoder, default_event\n"
            "observed = np.array(['case'] * 4 + ['control'] * 6)\n"
            "called = np.array(['case', 'case', 'case', 'control', 'case'] + ['control'] * 5)\n"
            "event, why = default_event(observed)      # Upload & Audit's suggestion\n"
            "enc = EventEncoder(other='control', event=event)\n"
            "y, pred = enc.transform(observed), enc.transform(called)   # the event is 1\n"
            "result = {'event': f'{event} ({why})',\n"
            "          'F1': f1_metric(y, pred, classes=[0, 1]),\n"
            "          # for contrast only; the app does not report these\n"
            "          'F1_control': f1_metric(1 - y, 1 - pred, classes=[0, 1]),\n"
            "          'F1_weighted': f1_score(y, pred, average='weighted')}"),
        steps=(
            S("The event is the less frequent class, 4 of 10 rows; the split encodes it as 1",
              r"\text{case} \to 1,\quad \text{control} \to 0"),
            S("Counts for the event", r"TP = 3,\quad FN = 1,\quad FP = 1"),
            S("Its F1", r"F_1 = \frac{2\cdot 3}{2\cdot 3 + 1 + 1} = 0.75"),
            S("For contrast, *control* as the event (the label that sorts last)",
              r"F_{1,\text{control}} = \frac{2\cdot 5}{2\cdot 5 + 1 + 1} = 0.833333"),
            S("Weighted by the class shares 0.4 and 0.6", r"0.4\cdot 0.75 + 0.6\cdot 0.833333 = 0.8"),
        ),
        r_code=(
            "y <- c(rep(\"case\", 4), rep(\"control\", 6)); p <- c(\"case\", \"case\", \"case\", \"control\", \"case\", rep(\"control\", 5))\n"
            "f1 <- function(k) 2 * sum(p == k & y == k) / (2 * sum(p == k & y == k) + sum(p == k & y != k) + sum(p != k & y == k))\n"
            "c(F1 = f1(\"case\"), F1_control = f1(\"control\"),\n"
            "  F1_weighted = mean(y == \"case\") * f1(\"case\") + mean(y == \"control\") * f1(\"control\"))"),
        values=(
            Value("F1", "F1 (event: case)", 6 / 8),
            Value("F1_control", "F1 with *control* as the event (contrast)", 10 / 12),
            Value("F1_weighted", "Weighted F1 (contrast, not reported)", 0.4 * 0.75 + 0.6 * 10 / 12),
        ),
    ),
)

ROC_AUC = Entry(
    anchor="roc-auc",
    title="ROC-AUC: two classes, and macro one-vs-rest for three or more",
    group="performance",
    summary="The probability that a randomly chosen event row gets a higher predicted risk than a randomly chosen non-event row; it ranks models on Train & Compare.",
    surfaces=("Train & Compare (ranks the models)", "Report Export", "Sensitivity Analysis"),
    kind="library",
    formula=(
        F(r"\mathrm{AUC} = \frac{1}{n_1 n_0}\sum_{i:\,y_i = 1}\ \sum_{j:\,y_j = 0}"
          r"\Big(\mathbf{1}[p_i > p_j] + \tfrac{1}{2}\,\mathbf{1}[p_i = p_j]\Big)",
          "two classes: the share of event / non-event pairs ranked correctly"),
        F(r"\mathrm{AUC}_{\text{macro}} = \frac{1}{K}\sum_{k=1}^{K}\mathrm{AUC}\big(\text{class }k\text{ vs the rest, on column }k\big)",
          "three or more classes"),
    ),
    implementation=(
        "`ml/eval.py` `calculate_classification_metrics` calls `sklearn.metrics.roc_auc_score"
        "(y_true, y_proba[:, 1])` for two classes (column 1 is the event; see *F1* for how it "
        "is set) and `roc_auc_score(y_true, y_proba, multi_class='ovr', "
        "average='macro')` for more. Out-of-fold, each fold's AUC is computed the same way "
        "(`_auc_from_proba`) and the table shows their mean ± SD."),
    meaning=(
        "0.5 is a coin toss and 1.0 is perfect separation. AUC is about ranking only: a model "
        "whose risks are all twice too high has the same AUC as a well-calibrated one, so read "
        "it with the calibration numbers. An AUC of 0.75 means that in 75% of event/non-event "
        "pairs the event row got the higher risk. For two classes it is the same whichever "
        "class is the event: each pair is ranked the same way, seen from the other side."),
    verification=(
        "`tests/r/library_metrics_reference.R` computes the Mann–Whitney form and the macro "
        "one-vs-rest mean in base R; `tests/test_library_metrics_match_r.py` and "
        "`tests/test_one_pr_auc_and_one_multiclass_auc.py` pin them."),
    rows=(TableRow("calculate_classification_metrics (roc_auc_score; multi_class='ovr', average='macro')", SKL,
                   "R 4.6.0 Mann-Whitney pair count and macro one-vs-rest mean (tests/r/library_metrics_reference.R), pinned in tests/test_library_metrics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/library_metrics_reference.R",),
    pytests=("tests/test_library_metrics_match_r.py", "tests/test_one_pr_auc_and_one_multiclass_auc.py"),
    conventions=(
        Convention("Macro versus weighted one-vs-rest",
                   "For three or more classes the app averages the one-vs-rest AUCs with equal "
                   "weight (macro). The weighted average (each class by its share of rows) "
                   "leans toward the common classes; in the example below it is 0.847 against "
                   "the macro 0.884. The app reports one multiclass AUC, the macro one, on every "
                   "page. R's `pROC::multiclass.roc` reports a third number, Hand and Till's "
                   "(2001) pairwise M, which the app does not use."),
    ),
    references=("Hanley JA, McNeil BJ. Radiology 1982;143:29-36.",
                "scikit-learn User Guide, section 3.4 'Receiver operating characteristic (ROC)'."),
    example=Example(
        data=(
            T(("$i$", "$y_i$", "$p_i$"), (1, 0, 0.1), (2, 0, 0.4), (3, 1, 0.35), (4, 1, 0.8),
              caption="Two classes"),
            T(("$i$", "$y_i$", r"$p_{i0}$", r"$p_{i1}$", r"$p_{i2}$"),
              (1, 0, 0.7, 0.2, 0.1), (2, 0, 0.5, 0.3, 0.2), (3, 0, 0.2, 0.5, 0.3),
              (4, 1, 0.3, 0.6, 0.1), (5, 1, 0.4, 0.4, 0.2), (6, 2, 0.1, 0.3, 0.6),
              caption="Three classes: one probability column per class"),
        ),
        code=(
            "import numpy as np\n"
            "from sklearn.metrics import roc_auc_score\n"
            "from ml.eval import calculate_classification_metrics\n"
            "y2 = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])\n"
            "m2 = calculate_classification_metrics(y2, (p >= 0.5).astype(int), np.column_stack([1 - p, p]))\n"
            "y3 = np.array([0, 0, 0, 1, 1, 2])\n"
            "P3 = np.array([[.7, .2, .1], [.5, .3, .2], [.2, .5, .3], [.3, .6, .1], [.4, .4, .2], [.1, .3, .6]])\n"
            "m3 = calculate_classification_metrics(y3, P3.argmax(axis=1), P3)\n"
            "result = {'AUC_binary': m2['ROC-AUC'], 'AUC_macro': m3['ROC-AUC'],\n"
            "          # for contrast only; the app does not report this one\n"
            "          'AUC_weighted': roc_auc_score(y3, P3, multi_class='ovr', average='weighted')}"),
        steps=(
            S("Two classes: of the four event / non-event pairs, three are ranked correctly "
              "($0.35 > 0.1$, $0.8 > 0.1$, $0.8 > 0.4$; not $0.35 < 0.4$)", r"\mathrm{AUC} = \tfrac{3}{4} = 0.75"),
            S("Class 0 vs the rest, on $p_{i0}$: $3 + 3 + 1$ of $3 \\times 3$ pairs", r"\mathrm{AUC}_0 = \tfrac{7}{9}"),
            S("Class 1 vs the rest, on $p_{i1}$: $4 + 3$ of $2 \\times 4$ pairs", r"\mathrm{AUC}_1 = \tfrac{7}{8}"),
            S("Class 2 vs the rest, on $p_{i2}$: $5$ of $1 \\times 5$ pairs", r"\mathrm{AUC}_2 = 1"),
            S("Macro: the plain mean", r"\tfrac{1}{3}\left(\tfrac{7}{9} + \tfrac{7}{8} + 1\right) = 0.884259"),
            S("Weighted, by class shares $3, 2, 1$ of $6$", r"\tfrac{1}{6}\left(3\cdot\tfrac{7}{9} + 2\cdot\tfrac{7}{8} + 1\right) = 0.847222"),
        ),
        r_code=(
            "auc <- function(s, e) mean(outer(s[e], s[!e], function(a, b) (a > b) + 0.5 * (a == b)))\n"
            "y3 <- c(0, 0, 0, 1, 1, 2); P <- rbind(c(.7, .2, .1), c(.5, .3, .2), c(.2, .5, .3), c(.3, .6, .1), c(.4, .4, .2), c(.1, .3, .6))\n"
            "a <- sapply(0:2, function(k) auc(P[, k + 1], y3 == k))\n"
            "c(AUC_binary = auc(c(0.1, 0.4, 0.35, 0.8), c(0, 0, 1, 1) == 1), AUC_macro = mean(a), AUC_weighted = sum(a * table(y3)) / length(y3))"),
        values=(
            Value("AUC_binary", "AUC, two classes", 3 / 4),
            Value("AUC_macro", "AUC, macro one-vs-rest", (7 / 9 + 7 / 8 + 1) / 3),
            Value("AUC_weighted", "Weighted one-vs-rest (contrast)", (3 * 7 / 9 + 2 * 7 / 8 + 1) / 6),
        ),
    ),
)

AVERAGE_PRECISION = Entry(
    anchor="average-precision",
    title="Average precision (PR-AUC)",
    group="performance",
    summary="A summary of the precision–recall curve for a two-class outcome: the precision at each event row's threshold, weighted by the recall it adds.",
    surfaces=("Train & Compare", "Report Export"),
    kind="library",
    formula=(
        F(r"P_k = \frac{\#\{\text{events with } p \ge t_k\}}{\#\{\text{rows with } p \ge t_k\}} \qquad "
          r"R_k = \frac{\#\{\text{events with } p \ge t_k\}}{\#\{\text{events}\}}",
          "at each distinct threshold $t_k$, highest risk first"),
        F(r"\mathrm{AP} = \sum_k (R_k - R_{k-1})\,P_k", "a step sum, no interpolation"),
    ),
    implementation=(
        "`ml/eval.py` `calculate_classification_metrics` calls `sklearn.metrics."
        "average_precision_score(y_true, y_proba[:, 1])` (defaults: `pos_label=1`, no "
        "weights); class 1 and column 1 are the event named on Upload & Audit (see *F1*). The "
        "column is labeled *Average precision (PR-AUC) (event: obese)* "
        "(`metric_display_names`), and the precision–recall plot's title names the event and "
        "gives the same number. Two-class outcomes only."),
    meaning=(
        "Read it against the event rate: a model that ranks at random scores about the share "
        "of events (0.10 for a 10% outcome), not 0.5. It rewards putting events at the top of "
        "the ranking, which is what matters when only the highest-risk people will be "
        "followed up. Unlike AUC, it changes when the other class is the event: the curve is "
        "then about finding the other class, and its baseline is that class's share."),
    verification=(
        "`tests/r/library_metrics_reference.R` computes the step sum in base R; "
        "`tests/test_library_metrics_match_r.py` and "
        "`tests/test_one_pr_auc_and_one_multiclass_auc.py` pin it."),
    rows=(TableRow("calculate_classification_metrics (average_precision_score)", SKL,
                   "R 4.6.0 base-R step sum (tests/r/library_metrics_reference.R), pinned in tests/test_library_metrics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/library_metrics_reference.R",),
    pytests=("tests/test_library_metrics_match_r.py", "tests/test_one_pr_auc_and_one_multiclass_auc.py"),
    conventions=(
        Convention("Average precision versus the trapezoid area",
                   "The area under the precision–recall curve can also be computed with the "
                   "trapezoid rule (`sklearn.metrics.auc(recall, precision)`, or "
                   "`PRROC`-style linear interpolation). Linear interpolation between "
                   "precision–recall points is not achievable by any classifier and is often "
                   "optimistic (Davis & Goadrich, 2006). The app reports only the step sum, "
                   "and names it. In the example below the trapezoid gives 0.792 against "
                   "average precision 0.833."),
    ),
    references=("Davis J, Goadrich M. The relationship between precision-recall and ROC curves. ICML 2006.",
                "scikit-learn User Guide, section 3.4 'Precision, recall and F-measures'."),
    example=Example(
        data=(T(("$i$", "$y_i$", "$p_i$"), (1, 0, 0.1), (2, 0, 0.4), (3, 1, 0.35), (4, 1, 0.8)),),
        code=(
            "import numpy as np\n"
            "from sklearn.metrics import auc, precision_recall_curve\n"
            "from ml.eval import calculate_classification_metrics\n"
            "y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])\n"
            "m = calculate_classification_metrics(y, (p >= 0.5).astype(int), np.column_stack([1 - p, p]))\n"
            "prec, rec, _ = precision_recall_curve(y, p)\n"
            "result = {'AP': m['PR-AUC'],\n"
            "          # for contrast only; the app does not report this one\n"
            "          'trapezoid': auc(rec, prec)}"),
        steps=(
            S("Threshold $0.8$ (an event)", r"P = \tfrac{1}{1},\quad R = \tfrac{1}{2}"),
            S("Threshold $0.4$ (a non-event)", r"P = \tfrac{1}{2},\quad R = \tfrac{1}{2}"),
            S("Threshold $0.35$ (an event)", r"P = \tfrac{2}{3},\quad R = 1"),
            S("Average precision", r"\tfrac{1}{2}\cdot 1 + 0\cdot\tfrac{1}{2} + \tfrac{1}{2}\cdot\tfrac{2}{3} = 0.833333"),
            S("For contrast, the trapezoid through $(R, P) = (0, 1), (0.5, 1), (0.5, 0.5), (1, \\tfrac{2}{3})$",
              r"0.5\cdot\tfrac{1 + 1}{2} + 0.5\cdot\tfrac{0.5 + 2/3}{2} = 0.791667"),
        ),
        r_code=(
            "y <- c(0, 0, 1, 1); p <- c(0.1, 0.4, 0.35, 0.8); o <- order(-p)\n"
            "tp <- cumsum(y[o]); P <- tp / seq_along(o); R <- tp / sum(y)\n"
            "c(AP = sum(diff(c(0, R)) * P), trapezoid = sum(diff(c(0, R)) * (c(1, P[-length(P)]) + P) / 2))"),
        values=(
            Value("AP", "Average precision", 0.5 * 1 + 0 * 0.5 + 0.5 * (2 / 3)),
            Value("trapezoid", "Trapezoid area (contrast)", 0.5 * (1 + 1) / 2 + 0.5 * (0.5 + 2 / 3) / 2),
        ),
    ),
)

CV_SUMMARIES = Entry(
    anchor="cross-validation-summaries",
    title="Cross-validation summaries and fold-by-fold differences",
    group="performance",
    summary="Each model's metric in every fold, its mean ± sample SD and range, and how each model differs from the best one fold by fold. No p-value is given.",
    surfaces=("Train & Compare: Performance on unseen data", "Report Export"),
    kind="custom",
    formula=(
        F(r"\bar s = \frac{1}{K}\sum_{k=1}^{K} s_k \qquad "
          r"\mathrm{SD} = \sqrt{\frac{1}{K-1}\sum_{k=1}^{K}(s_k - \bar s)^2}",
          "$s_k$ is the metric on fold $k$'s held-out rows: RMSE for a continuous outcome, AUC for a binary one"),
        F(r"\Delta_k = s_k(\text{model}) - s_k(\text{best})",
          "Train & Compare: mean, range, and the number of folds where the best did better; "
          r"Report Export: $\Delta = A - B$ with mean, SD and range"),
    ),
    implementation=(
        "The application's own code. `ml/eval.py` `perform_cross_validation(..., "
        "return_predictions=True)` fits each fold with the preprocessing refitted inside the "
        "fold and keeps the held-out predictions; each fold's metrics are computed from them "
        "(`calculate_regression_metrics`, `_auc_from_proba`). `ml/unseen_performance.py` "
        "`performance_rows` takes the mean, `numpy.std(..., ddof=1)`, min and max; "
        "`ranked` and `best_models` order the table and report a tie when the leaders print "
        "the same; `differences_from_best` gives Δ. Report Export uses `ml/eval.py` "
        "`cv_fold_differences`. Folds: `StratifiedKFold` (classes) or `KFold`, "
        "`shuffle=True, random_state=42`; `GroupKFold`/`StratifiedGroupKFold` when the split "
        "kept each person's rows together; `TimeSeriesSplit` for a chronological split.\n\n"
        "When cross-validation is off, the validation set decides instead, and the gap between "
        "the first two models gets a 95% percentile bootstrap interval over 1,000 resamples "
        "of the validation rows (`validation_gap_interval`, seed 0)."),
    meaning=(
        "The mean is the expected score of this modeling recipe on new rows from the same "
        "population; the SD and range show how much it moved between folds. Fold scores are "
        "not independent (folds share most of their training rows), so a paired t-test or "
        "Wilcoxon test on them gives p-values that are too small (Nadeau & Bengio, 2003). "
        "That is why no p-value is shown. Read the spread of Δ beside its mean: a model that "
        "is better in 5 of 5 folds, by a margin larger than the fold-to-fold spread, is "
        "consistently better on these folds; one better in 3 of 5 is not. Neither is a test: "
        "the same dependence applies, and even with independent folds 5 of 5 would give a "
        "two-sided sign-test $p$ of 0.0625."),
    verification=(
        "The per-fold metrics are the regression and classification metrics above, each "
        "checked against R. The summaries are means, sample SDs and differences: "
        "`tests/r/model_validity_reference.R` checks the fold SD (sd()), and "
        "`tests/test_fold_scores_get_no_p_values.py` and "
        "`tests/test_performance_is_decided_on_unseen_rows.py` hold the table to these "
        "definitions. The worked example is checked against base R."),
    rows=(TableRow("performance_rows, differences_from_best (ml/unseen_performance.py); cv_fold_differences (ml/eval.py)",
                   "custom (application code)",
                   "R 4.6.0 mean()/sd()/range() (tests/r/model_validity_reference.R; worked example agrees with R 4.6.0); tests/test_fold_scores_get_no_p_values.py"),
          TableRow("perform_cross_validation (KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit)", SKL,
                   "documentation check of fold construction; tests/test_cv_strategies.py, tests/test_cv_keeps_out_of_fold_predictions.py"),
          TableRow("validation_gap_interval (percentile bootstrap, 1,000 resamples, seed 0)", "custom (application code)",
                   "definition check; tests/test_performance_is_decided_on_unseen_rows.py")),
    r_scripts=("tests/r/model_validity_reference.R",),
    pytests=("tests/test_fold_scores_get_no_p_values.py", "tests/test_performance_is_decided_on_unseen_rows.py",
             "tests/test_cv_keeps_out_of_fold_predictions.py"),
    conventions=(
        Convention("Sample SD ($n - 1$) everywhere",
                   "Every SD the app prints (folds, seeds, residuals, Bland–Altman, Table 1) "
                   "divides by $n - 1$, as R's `sd()`. NumPy's default `np.std` divides by $n$; "
                   "the app passes `ddof=1`. The one exception is permutation importance's *Std*, "
                   "which is scikit-learn's (see that entry)."),
        Convention("No test on fold scores",
                   "Some tools print a paired t-test across folds. Its p-value assumes the "
                   "folds are independent samples, which they are not. Corrected resampled "
                   "t-tests exist (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004) but need "
                   "repeated cross-validation; the app shows the differences and their spread "
                   "instead."),
    ),
    references=("Nadeau C, Bengio Y. Inference for the generalization error. Machine Learning 2003;52:239-281.",
                "Hastie T, Tibshirani R, Friedman J. The Elements of Statistical Learning, 2nd ed., section 7.10."),
    example=Example(
        data=(T(("Fold $k$", "Model A: $s_k$", "Model B: $s_k$"),
                (1, 2.0, 2.3), (2, 2.4, 2.5), (3, 2.2, 2.1), (4, 1.8, 2.2), (5, 2.6, 2.9),
                caption="RMSE in each of five folds (lower is better)"),),
        code=(
            "from ml.eval import cv_fold_differences\n"
            "from ml.unseen_performance import (CV, Basis, best_models, differences_from_best,\n"
            "                                   performance_rows)\n"
            "folds = {'A': [2.0, 2.4, 2.2, 1.8, 2.6], 'B': [2.3, 2.5, 2.1, 2.2, 2.9]}\n"
            "results = {m: {'cv_results': {'scores': v, 'fold_metrics': {'RMSE': v, 'MAE': v, 'R2': v}}}\n"
            "           for m, v in folds.items()}\n"
            "rows = performance_rows(results, 'regression', Basis(CV, '5-fold cross-validation', 'out-of-fold rows', n_folds=5))\n"
            "best = best_models(rows, 'regression')[0]\n"
            "d = differences_from_best(rows, 'regression', best)['B']\n"
            "export = cv_fold_differences(['A', 'B'], results)[('A', 'B')]\n"
            "a = rows[0]\n"
            "result = {'mean_A': a['primary'], 'sd_A': a['sd'], 'min_A': a['fold_min'], 'max_A': a['fold_max'],\n"
            "          'mean_delta': d['mean'], 'min_delta': d['min'], 'max_delta': d['max'],\n"
            "          'best_better': d['best_better'], 'sd_delta_export': export['sd_delta'],\n"
            "          'best_is_A': float(best == 'A')}"),
        steps=(
            S("Model A's mean", r"\bar s_A = \tfrac{1}{5}(2.0 + 2.4 + 2.2 + 1.8 + 2.6) = 2.2"),
            S("Its SD, from deviations $(-0.2,\\ 0.2,\\ 0,\\ -0.4,\\ 0.4)$", r"\sqrt{0.4/4} = 0.316228"),
            S("Its range", r"1.8 \text{ to } 2.6"),
            S("Model B's mean is $2.4$, so A is best", r"\text{best} = A \;(1)"),
            S("Differences $\\Delta = B - A$", r"(0.3,\ 0.1,\ -0.1,\ 0.4,\ 0.3)"),
            S("Mean and range of $\\Delta$", r"\bar\Delta = 0.2,\quad -0.1 \text{ to } 0.4"),
            S("Folds where A did better ($\\Delta > 0$)", r"4 \text{ of } 5"),
            S("SD of $\\Delta$ (Report Export), deviations $(0.1,\\ -0.1,\\ -0.3,\\ 0.2,\\ 0.1)$", r"\sqrt{0.16/4} = 0.2"),
        ),
        r_code=(
            "a <- c(2.0, 2.4, 2.2, 1.8, 2.6); b <- c(2.3, 2.5, 2.1, 2.2, 2.9); d <- b - a\n"
            "c(mean_A = mean(a), sd_A = sd(a), min_A = min(a), max_A = max(a), mean_delta = mean(d), min_delta = min(d), max_delta = max(d), best_better = sum(d > 0), sd_delta_export = sd(d), best_is_A = as.numeric(mean(a) < mean(b)))"),
        values=(
            Value("mean_A", "Model A: mean RMSE", 11 / 5),
            Value("sd_A", "Model A: SD across folds", math.sqrt(0.4 / 4)),
            Value("min_A", "Model A: lowest fold", 1.8),
            Value("max_A", "Model A: highest fold", 2.6),
            Value("mean_delta", r"Mean $\Delta$ (B − A)", 0.2),
            Value("min_delta", r"Smallest $\Delta$", -0.1),
            Value("max_delta", r"Largest $\Delta$", 0.4),
            Value("best_better", "Folds where A did better", 4),
            Value("sd_delta_export", r"SD of $\Delta$ (Report Export)", math.sqrt(0.16 / 4)),
            Value("best_is_A", "A is the best model (1 = yes)", 1),
        ),
    ),
)

ENTRIES = (REGRESSION_METRICS, ACCURACY_LOG_LOSS, F1_SCORE, ROC_AUC, AVERAGE_PRECISION, CV_SUMMARIES)
