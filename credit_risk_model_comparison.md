Credit Risk Model comparison
================
Diego Martinez
2026-07-01

- [Business problem](#business-problem)
- [Data source](#data-source)
- [Tools](#tools-used)
- [Data Loading](#data-loading)
- [Data quality check](#data-quality-check)
- [Data cleaning](#data-cleaning)
- [Feature engineering](#feature-engineering)
- [Analysis](#analysis)
 - [Train/test split](#traintest-split)
 - [Model 1 - Logistic Regression](#model-1--logistic-regression)
 - [Model 2 - Support Vector Machine (linear kernel,
 class-weighted)](#model-2--support-vector-machine-linear-kernel-class-weighted)
 - [Model 3 - Decision Tree](#model-3--decision-tree)
 - [Business-driven threshold
 selection](#business-driven-threshold-selection)
- [Model evaluation](#model-evaluation)
- [Visualizations](#visualizations)
- [Findings](#findings)
- [Business recommendations](#business-recommendations)
- [Limitations](#limitations)

------------------------------------------------------------------------

# Business problem

> Which classification approach best predicts credit risk, and - more
> importantly for the business - how should the model's decision
> threshold be set given that not all mistakes cost the same?

A lender evaluating loan applicants faces two different kinds of
mistakes: **approving a borrower who turns out to default** (a direct
financial loss), and **rejecting a borrower who would have repaid** (a
missed revenue opportunity, but a much smaller one). Treating these two
error types as equally costly - which is what a default 0.5 probability
threshold implicitly does - is usually the wrong choice for a lending
business. This project builds three classification models on credit
application data, compares them with standard classification metrics,
and then shows concretely how picking a threshold that reflects the
*business* cost of each error (not just the statistically "optimal" 0.5
cutoff) changes which applicants get approved.

------------------------------------------------------------------------

# Data source

The [Statlog (German Credit
Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
dataset from the UCI Machine Learning Repository - 1,000 loan
applicants, each described by 20 attributes (checking account status,
credit history, loan purpose, amount, duration, employment,
demographics, etc.) and labeled `Good` or `Bad` credit risk. This is a
standard, widely used public benchmark dataset for credit scoring
research and examples - not real applicant data, and not tied to any
real financial institution. It ships pre-processed
(numeric/dummy-encoded) as the `GermanCredit` dataset built into R's
`caret` package, so **no manual download or data file is required** to
run this notebook.

------------------------------------------------------------------------

# Tools

R (`caret`, `e1071`, `rpart`, `rpart.plot`, `ROCR`, `ggplot2`, `dplyr`)

------------------------------------------------------------------------

# Data Loading

``` r
library(caret)
library(dplyr)
library(ggplot2)

data(GermanCredit)
cat("Rows:", nrow(GermanCredit), " Columns:", ncol(GermanCredit), "\n")
```

 ## Rows: 1000 Columns: 62

``` r
str(GermanCredit[, 1:10])
```

 ## 'data.frame': 1000 obs. of 10 variables:
 ## $ Duration : int 6 48 12 42 24 36 24 36 12 30 ...
 ## $ Amount : int 1169 5951 2096 7882 4870 9055 2835 6948 3059 5234 ...
 ## $ InstallmentRatePercentage: int 4 2 2 2 3 2 3 2 2 4 ...
 ## $ ResidenceDuration : int 4 2 3 4 4 4 4 2 4 2 ...
 ## $ Age : int 67 22 49 45 53 35 53 35 61 28 ...
 ## $ NumberExistingCredits : int 2 1 1 1 2 1 1 1 1 2 ...
 ## $ NumberPeopleMaintenance : int 1 1 2 2 2 2 1 1 1 1 ...
 ## $ Telephone : num 0 1 1 1 1 0 1 0 1 1 ...
 ## $ ForeignWorker : num 1 1 1 1 1 1 1 1 1 1 ...
 ## $ Class : Factor w/ 2 levels "Bad","Good": 2 1 2 2 1 2 2 2 2 1 ...

------------------------------------------------------------------------

# Data quality check

``` r
cat("Missing values:", sum(is.na(GermanCredit)), "\n")
```

 ## Missing values: 0

``` r
cat("Duplicate rows:", sum(duplicated(GermanCredit)), "\n")
```

 ## Duplicate rows: 0

``` r
cat("\nClass balance:\n")
```

 ## 
 ## Class balance:

``` r
print(table(GermanCredit$Class))
```

 ## 
 ## Bad Good 
 ## 300 700

``` r
print(round(prop.table(table(GermanCredit$Class)) * 100, 1))
```

 ## 
 ## Bad Good 
 ## 30 70

``` r
summary(GermanCredit[, c("Duration", "Amount", "Age", "InstallmentRatePercentage")])
```

 ## Duration Amount Age InstallmentRatePercentage
 ## Min. : 4.0 Min. : 250 Min. :19.00 Min. :1.000 
 ## 1st Qu.:12.0 1st Qu.: 1366 1st Qu.:27.00 1st Qu.:2.000 
 ## Median :18.0 Median : 2320 Median :33.00 Median :3.000 
 ## Mean :20.9 Mean : 3271 Mean :35.55 Mean :2.973 
 ## 3rd Qu.:24.0 3rd Qu.: 3972 3rd Qu.:42.00 3rd Qu.:4.000 
 ## Max. :72.0 Max. :18424 Max. :75.00 Max. :4.000

> **Summary:** no missing values and no duplicate rows. The dataset is
> moderately imbalanced (70% Good / 30% Bad), which matters for model
> evaluation - accuracy alone can look deceptively good on an imbalanced
> dataset, which is part of why this project reports precision, recall,
> and AUC alongside it, not accuracy on its own.

------------------------------------------------------------------------

# Data cleaning

The dataset arrives already numeric/dummy-encoded (one column per
categorical level), so no type conversion is needed. The one real
cleaning step is removing **near-zero-variance columns** - dummy columns
where almost every applicant has the same value, which add noise and
instability to model fitting without adding real predictive signal. This
uses `caret::nearZeroVar()` rather than a hand-picked column list, so
the criterion for removal is explicit and reproducible.

``` r
GermanCredit$Class <- as.factor(as.numeric(GermanCredit$Class == "Good")) # 1 = Good, 0 = Bad

nzv_cols <- nearZeroVar(GermanCredit)
cat("Near-zero-variance columns removed (", length(nzv_cols), "):\n", sep = "")
```

 ## Near-zero-variance columns removed (13):

``` r
print(names(GermanCredit)[nzv_cols])
```

 ## [1] "ForeignWorker" "CreditHistory.NoCredit.AllPaid" 
 ## [3] "CreditHistory.ThisBank.AllPaid" "Purpose.DomesticAppliance" 
 ## [5] "Purpose.Repairs" "Purpose.Vacation" 
 ## [7] "Purpose.Retraining" "Purpose.Other" 
 ## [9] "SavingsAccountBonds.gt.1000" "Personal.Female.Single" 
 ## [11] "OtherDebtorsGuarantors.CoApplicant" "OtherInstallmentPlans.Stores" 
 ## [13] "Job.UnemployedUnskilled"

``` r
GermanCredit <- GermanCredit[, -nzv_cols]
cat("\nShape after cleaning:", nrow(GermanCredit), "rows x", ncol(GermanCredit), "columns\n")
```

 ## 
 ## Shape after cleaning: 1000 rows x 49 columns

------------------------------------------------------------------------

# Feature engineering

No additional feature engineering was applied - the built-in dataset is
already one-hot encoded and scaled reasonably for the models used here
(logistic regression, linear-kernel SVM, and a decision tree, none of
which require the min-max normalization a distance-based model like KNN
would need).

------------------------------------------------------------------------

# Analysis

## Train/test split

An 80/20 split, seeded for reproducibility. All three models are trained
and evaluated on the *same* split, so the comparison between them is
apples to apples.

``` r
set.seed(2024)
train_index <- sample(seq_len(nrow(GermanCredit)), size = 0.8 * nrow(GermanCredit))
train <- GermanCredit[train_index, ]
test <- GermanCredit[-train_index, ]

cat("Train:", nrow(train), " Test:", nrow(test), "\n")
```

 ## Train: 800 Test: 200

``` r
cat("Train class balance:", round(prop.table(table(train$Class)) * 100, 1), "\n")
```

 ## Train class balance: 28.6 71.4

``` r
cat("Test class balance: ", round(prop.table(table(test$Class)) * 100, 1), "\n")
```

 ## Test class balance: 35.5 64.5

## Model 1 - Logistic Regression

``` r
glm_fit <- glm(Class ~ ., data = train, family = binomial)
prob_test_glm <- predict(glm_fit, newdata = test, type = "response")
pred_glm_default <- factor(as.numeric(prob_test_glm >= 0.5), levels = c(0, 1))
```

## Model 2 - Support Vector Machine (linear kernel, class-weighted)

Class weights are set so the model penalizes misclassifying a Bad-credit
applicant more heavily during training - a first pass at
cost-sensitivity, independent of the threshold-tuning approach used for
logistic regression below.

``` r
library(e1071)
svm_fit <- svm(
 Class ~ ., data = train, kernel = "linear",
 class.weights = c("0" = 5, "1" = 1),
 probability = TRUE
)
svm_pred_raw <- predict(svm_fit, newdata = test, probability = TRUE)
prob_test_svm <- attr(svm_pred_raw, "probabilities")[, "1"]
pred_svm <- svm_pred_raw
```

## Model 3 - Decision Tree

``` r
library(rpart)
library(rpart.plot)
tree_fit <- rpart(Class ~ ., data = train, method = "class")
pred_tree <- predict(tree_fit, test, type = "class")
prob_test_tree <- predict(tree_fit, test, type = "prob")[, "1"]

rpart.plot(tree_fit, extra = 104, yesno = 2, main = "Decision Tree - Credit Risk")
```

<img src="credit_risk_model_comparison_files/figure-gfm/model-tree-1.png" alt="" style="display: block; margin: auto;" />

## Business-driven threshold selection

The default 0.5 threshold treats "approve a Bad applicant" and "reject a
Good applicant" as equally costly. They're not. Using a cost function
that weights **approving a Bad applicant 5x more heavily** than
**rejecting a Good applicant** (a defensible starting assumption for a
lending business - a missed interest payment or default is a direct
loss, a foregone approval is an opportunity cost), the optimal threshold
is found by grid search on the *training* set only, then applied once to
the test set.

``` r
cost_function <- function(actual, predicted_prob, cutoff,
 weight_approve_bad = 5, weight_reject_good = 1) {
 predicted_good <- (predicted_prob >= cutoff)
 approve_bad <- (actual == 0) & (predicted_good == TRUE) # actually Bad, approved -> costly
 reject_good <- (actual == 1) & (predicted_good == FALSE) # actually Good, rejected -> less costly
 mean(weight_approve_bad * approve_bad + weight_reject_good * reject_good)
}

prob_train_glm <- predict(glm_fit, type = "response")
cutoff_grid <- seq(0.01, 0.99, by = 0.01)
train_costs <- sapply(cutoff_grid, function(c)
 cost_function(as.numeric(as.character(train$Class)), prob_train_glm, c))

optimal_cutoff <- cutoff_grid[which.min(train_costs)]
cat("Business-optimal cutoff (weight approve-bad = 5x reject-good):", optimal_cutoff, "\n")
```

 ## Business-optimal cutoff (weight approve-bad = 5x reject-good): 0.88

``` r
cat("Default statistical cutoff: 0.5\n")
```

 ## Default statistical cutoff: 0.5

``` r
plot(cutoff_grid, train_costs, type = "l", col = "darkred", lwd = 2,
 main = "Weighted Cost vs. Cutoff (Training Set)",
 xlab = "Probability Cutoff", ylab = "Average Weighted Cost")
abline(v = optimal_cutoff, col = "blue", lty = 2)
```

<img src="credit_risk_model_comparison_files/figure-gfm/cost-threshold-1.png" alt="" style="display: block; margin: auto;" />

``` r
pred_glm_costopt <- factor(as.numeric(prob_test_glm >= optimal_cutoff), levels = c(0, 1))
```

------------------------------------------------------------------------

# Model evaluation

A shared metrics function keeps every model's evaluation identical and
comparable.

``` r
library(ROCR)

evaluate_model <- function(actual, predicted_class, predicted_prob, model_name) {
 cm <- table(Actual = actual, Predicted = predicted_class)
 # Ensure a full 2x2 table even if a class is never predicted
 full_cm <- matrix(0, 2, 2, dimnames = list(Actual = c("0", "1"), Predicted = c("0", "1")))
 full_cm[rownames(cm), colnames(cm)] <- cm
 cm <- full_cm

 accuracy <- sum(diag(cm)) / sum(cm)
 precision <- cm["1", "1"] / sum(cm[, "1"])
 recall <- cm["1", "1"] / sum(cm["1", ])
 f1 <- 2 * precision * recall / (precision + recall)

 pred_obj <- prediction(predicted_prob, actual)
 auc <- unlist(slot(performance(pred_obj, "auc"), "y.values"))

 list(
 model = model_name, confusion_matrix = cm,
 metrics = tibble::tibble(
 Model = model_name,
 Accuracy = round(accuracy, 3), Precision = round(precision, 3),
 Recall = round(recall, 3), F1 = round(f1, 3), AUC = round(auc, 3)
 ),
 roc = performance(pred_obj, "tpr", "fpr")
 )
}

results_glm_default <- evaluate_model(test$Class, pred_glm_default, prob_test_glm, "Logistic (0.5 cutoff)")
results_glm_cost <- evaluate_model(test$Class, pred_glm_costopt, prob_test_glm, "Logistic (cost-optimal cutoff)")
results_svm <- evaluate_model(test$Class, pred_svm, prob_test_svm, "SVM (class-weighted)")
results_tree <- evaluate_model(test$Class, pred_tree, prob_test_tree, "Decision Tree")

all_results <- list(results_glm_default, results_glm_cost, results_svm, results_tree)

comparison_table <- dplyr::bind_rows(lapply(all_results, function(r) r$metrics))
comparison_table
```

 ## # A tibble: 4 × 6
 ## Model Accuracy Precision Recall F1 AUC
 ## <chr> <dbl> <dbl> <dbl> <dbl> <dbl>
 ## 1 Logistic (0.5 cutoff) 0.71 0.748 0.829 0.787 0.739
 ## 2 Logistic (cost-optimal cutoff) 0.55 0.842 0.372 0.516 0.739
 ## 3 SVM (class-weighted) 0.66 0.687 0.868 0.767 0.735
 ## 4 Decision Tree 0.65 0.693 0.822 0.752 0.661

**Confusion matrix - Logistic Regression, default 0.5 cutoff:**

``` r
results_glm_default$confusion_matrix
```

 ## Predicted
 ## Actual 0 1
 ## 0 35 36
 ## 1 22 107

**Confusion matrix - Logistic Regression, business-optimal cutoff:**

``` r
results_glm_cost$confusion_matrix
```

 ## Predicted
 ## Actual 0 1
 ## 0 62 9
 ## 1 81 48

> Compare these two confusion matrices directly: the cost-optimal cutoff
> produces far fewer "approve a Bad applicant" errors (top-right
> shrinks) at the cost of many more "reject a Good applicant" errors
> (bottom-left grows) - exactly the tradeoff the 5x cost weighting was
> designed to produce. Precision goes up, recall goes down, and overall
> accuracy actually *drops* - which is the point: accuracy is not the
> right metric to optimize when errors have unequal business cost.

------------------------------------------------------------------------

# Visualizations

``` r
class_df <- as.data.frame(table(GermanCredit$Class))
names(class_df) <- c("Class", "Count")
class_df$Class <- factor(class_df$Class, labels = c("Bad", "Good"))

p1 <- ggplot(class_df, aes(x = Class, y = Count, fill = Class)) +
 geom_col(width = 0.55) +
 geom_text(aes(label = Count), vjust = -0.4, fontface = "bold") +
 scale_fill_manual(values = c("Bad" = "#C0441A", "Good" = "#1A3A5C")) +
 labs(title = "Class Balance: Good vs. Bad Credit Risk", x = NULL, y = "Applicants") +
 theme_minimal(base_size = 13) +
 theme(legend.position = "none", plot.title = element_text(face = "bold"))
p1
```

<img src="credit_risk_model_comparison_files/figure-gfm/fig-class-balance-1.png" alt="" style="display: block; margin: auto;" />

``` r
ggsave("images/class-balance.png", p1, width = 6, height = 5, dpi = 150)
```

``` r
png("images/roc-curve-comparison.png", width = 900, height = 700, res = 100)
plot(results_glm_default$roc, col = "#1A3A5C", lwd = 2, main = "ROC Curve Comparison")
plot(results_svm$roc, col = "#C0441A", lwd = 2, add = TRUE)
plot(results_tree$roc, col = "#3D6B4F", lwd = 2, add = TRUE)
abline(a = 0, b = 1, lty = 2, col = "gray")
legend("bottomright",
 legend = c(sprintf("Logistic (AUC=%.3f)", results_glm_default$metrics$AUC),
 sprintf("SVM (AUC=%.3f)", results_svm$metrics$AUC),
 sprintf("Tree (AUC=%.3f)", results_tree$metrics$AUC)),
 col = c("#1A3A5C", "#C0441A", "#3D6B4F"), lwd = 2, bty = "n")
dev.off()
```

 ## quartz_off_screen 
 ## 2

``` r
# also display inline
plot(results_glm_default$roc, col = "#1A3A5C", lwd = 2, main = "ROC Curve Comparison")
plot(results_svm$roc, col = "#C0441A", lwd = 2, add = TRUE)
plot(results_tree$roc, col = "#3D6B4F", lwd = 2, add = TRUE)
abline(a = 0, b = 1, lty = 2, col = "gray")
legend("bottomright",
 legend = c(sprintf("Logistic (AUC=%.3f)", results_glm_default$metrics$AUC),
 sprintf("SVM (AUC=%.3f)", results_svm$metrics$AUC),
 sprintf("Tree (AUC=%.3f)", results_tree$metrics$AUC)),
 col = c("#1A3A5C", "#C0441A", "#3D6B4F"), lwd = 2, bty = "n")
```

<img src="credit_risk_model_comparison_files/figure-gfm/fig-roc-comparison-1.png" alt="" style="display: block; margin: auto;" />

``` r
metrics_long <- comparison_table |>
 tidyr::pivot_longer(cols = c(Accuracy, Precision, Recall, F1, AUC),
 names_to = "Metric", values_to = "Value")

p3 <- ggplot(metrics_long, aes(x = Metric, y = Value, fill = Model)) +
 geom_col(position = "dodge", width = 0.7) +
 scale_fill_manual(values = c(
 "Logistic (0.5 cutoff)" = "#1A3A5C",
 "Logistic (cost-optimal cutoff)" = "#2E8BA5",
 "SVM (class-weighted)" = "#C0441A",
 "Decision Tree" = "#3D6B4F"
 )) +
 labs(title = "Model Performance Comparison", x = NULL, y = NULL, fill = NULL) +
 theme_minimal(base_size = 12) +
 theme(plot.title = element_text(face = "bold"), legend.position = "bottom",
 legend.direction = "vertical")
p3
```

<img src="credit_risk_model_comparison_files/figure-gfm/fig-model-comparison-1.png" alt="" style="display: block; margin: auto;" />

``` r
ggsave("images/model-comparison.png", p3, width = 9, height = 6, dpi = 150)
```

``` r
best_model_idx <- which.max(sapply(all_results, function(r) r$metrics$AUC))
best_result <- all_results[[best_model_idx]]
cat("Best model by AUC:", best_result$model, "\n")
```

 ## Best model by AUC: Logistic (0.5 cutoff)

``` r
cm_df <- as.data.frame(as.table(best_result$confusion_matrix))
names(cm_df) <- c("Actual", "Predicted", "Freq")
cm_df$Actual <- factor(cm_df$Actual, labels = c("Bad", "Good"))
cm_df$Predicted <- factor(cm_df$Predicted, labels = c("Bad", "Good"))

p4 <- ggplot(cm_df, aes(x = Predicted, y = Actual, fill = Freq)) +
 geom_tile(color = "white") +
 geom_text(aes(label = Freq), size = 7, fontface = "bold") +
 scale_fill_gradient(low = "white", high = "#1A3A5C") +
 labs(title = paste("Confusion Matrix -", best_result$model), x = "Predicted", y = "Actual") +
 theme_minimal(base_size = 13) +
 theme(legend.position = "none", plot.title = element_text(face = "bold"))
p4
```

<img src="credit_risk_model_comparison_files/figure-gfm/fig-confusion-best-1.png" alt="" style="display: block; margin: auto;" />

``` r
ggsave("images/confusion-matrix-best-model.png", p4, width = 6, height = 5.5, dpi = 150)
```

``` r
coefs <- summary(glm_fit)$coefficients
coefs <- coefs[rownames(coefs) != "(Intercept)", ]
top_features <- coefs[order(-abs(coefs[, "z value"])), ][1:12, ]
top_df <- data.frame(
 Feature = rownames(top_features),
 Estimate = top_features[, "Estimate"]
)
top_df$Feature <- factor(top_df$Feature, levels = top_df$Feature[order(top_df$Estimate)])

p5 <- ggplot(top_df, aes(x = Estimate, y = Feature, fill = Estimate > 0)) +
 geom_col(width = 0.6) +
 scale_fill_manual(values = c("TRUE" = "#1A3A5C", "FALSE" = "#C0441A"),
 labels = c("TRUE" = "Increases odds of Good credit",
 "FALSE" = "Decreases odds of Good credit"),
 name = NULL) +
 labs(title = "Top 12 Logistic Regression Coefficients by |z-value|",
 subtitle = "Ranked by statistical significance, not just effect size",
 x = "Coefficient (log-odds)", y = NULL) +
 theme_minimal(base_size = 11) +
 theme(plot.title = element_text(face = "bold"), legend.position = "bottom")
p5
```

<img src="credit_risk_model_comparison_files/figure-gfm/fig-feature-importance-1.png" alt="" style="display: block; margin: auto;" />

``` r
ggsave("images/feature-importance.png", p5, width = 9, height = 6.5, dpi = 150)
```

------------------------------------------------------------------------

# Findings

*(Computed live in this notebook - re-running it reproduces these
numbers exactly.)*

- **Logistic regression has the highest AUC** (0.739) of the three
 models, narrowly ahead of the class-weighted SVM (0.735) and clearly
 ahead of the single decision tree (0.661) - consistent with this being
 a relatively small, linearly-separable-ish dataset where a simpler,
 well-regularized model holds up well against more flexible ones.
- **The decision threshold matters more than which model you pick.**
 Moving the logistic regression's cutoff from 0.5 to the
 business-optimal 0.88 - without changing the model at all - shifts
 precision from 0.748 to 0.842 and recall from 0.829 to 0.372. That's a
 bigger swing in outcomes than the difference between any two of the
 three models at their default settings.
- **`CheckingAccountStatus`, `Duration`, `Amount`, and `CreditHistory`
 are the strongest predictors** by statistical significance - see
 `feature-importance.png`. An applicant with a negative checking
 account balance has substantially lower odds of being rated Good
 credit, holding other factors constant.
- **Class-weighting the SVM's training objective and threshold-tuning
 the logistic regression's cutoff are two different levers for the same
 goal** (penalizing costly errors more) - they aren't interchangeable,
 and this project applies one to each model as a deliberate comparison
 rather than picking one approach and calling it done.

------------------------------------------------------------------------

# Business recommendations

- **Don't default to a 0.5 classification threshold for a lending
 decision.** The business-optimal cutoff here is dramatically different
 (0.88 vs. 0.5) once the actual cost asymmetry between approving a
 defaulter and rejecting a creditworthy applicant is made explicit - 
 and that asymmetry, not overall accuracy, is what should drive the
 threshold choice.
- **Use logistic regression as the primary model for this use case** - 
 it has the best AUC of the three, and unlike the SVM or tree, its
 coefficients are directly interpretable, which matters for a lending
 decision that likely needs to be explainable to applicants or
 regulators.
- **Revisit the 5:1 cost ratio with actual business figures** before
 deploying - it was used here as a reasonable, clearly-stated
 assumption to demonstrate the method, not derived from real loss data.
 The right ratio depends on actual default losses vs. actual
 foregone-approval revenue for a specific lender.
- **Monitor precision and recall separately, not just accuracy or AUC**,
 once any model is in production - a model can have a strong AUC and
 still make threshold-dependent decisions that are wrong for the
 business if the threshold isn't revisited periodically as the cost
 structure changes.

------------------------------------------------------------------------

# Limitations

- This is a well-known **public benchmark dataset**, not a real lender's
 data - the models and thresholds shown are for demonstrating the
 methodology, not a production credit-scoring recommendation for any
 real institution.
- The 5:1 cost ratio for approve-bad vs. reject-good is an illustrative
 assumption. A real deployment should derive this from actual expected
 loss (default rate × average loss given default) vs. actual expected
 margin on a rejected-but-creditworthy applicant.
- No cross-validation was used for final model evaluation - a single
 80/20 split was used consistently across all three models for a fair
 comparison, but reported metrics carry some sampling variance.
 `caret::train()` with repeated k-fold CV would give more robust
 estimates.
- The decision tree was left unpruned/default-parameterized; tuning its
 complexity parameter (`cp`) could change its relative ranking against
 the other two models.
- Next iteration: try a regularized logistic regression (`glmnet`,
 L1/L2) to handle the large number of dummy-encoded predictors more
 robustly, and a tree-based ensemble (random forest or gradient
 boosting) as a stronger nonlinear baseline than a single tree.
