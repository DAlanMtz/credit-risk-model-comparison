# Publication Notes

## Dataset source and license

`GermanCredit` is the UCI Machine Learning Repository's "Statlog (German Credit Data)" dataset, ships built into R's `caret` package. This is a standard, well-documented public academic benchmark dataset - one of the most widely used datasets in credit-scoring research and examples. No license concerns; no manual download or external data file required.

## A correction made during this cleanup pass

While consolidating three separate earlier analyses (logistic regression, SVM, and decision tree - each built on this same dataset) into one unified comparison, I found and fixed a **mislabeling bug in the original cost-function logic**.

The original logistic regression cost-sensitive threshold code was intended to weight "approving a Bad-credit applicant" 5x more heavily than "rejecting a Good-credit applicant" (a sensible business assumption, and clearly stated in the earlier analysis). However, the actual code computed the opposite: the variable *named* "FN" and given the 5x weight was actually computing "reject a Good applicant" cases, while the variable named "FP" (weighted 1x) was actually computing "approve a Bad applicant" cases - i.e., the weights were applied to the wrong error type, backwards from the stated intent.

This is fixed in `credit_risk_model_comparison.Rmd`'s cost function, which avoids the ambiguous FN/FP terminology entirely and instead names the two error types directly (`approve_bad`, `reject_good`) with a comment explaining which one is which. **This changed the computed business-optimal cutoff substantially** (previously an unnoticed near-default value; correctly computed, it's 0.88 - a much more conservative threshold, which makes sense once the cost weighting is actually applied to the intended error type). The published notebook reflects the corrected, verified logic.

## Cleanup performed

- Consolidated three separate R Markdown files (logistic regression, SVM, decision tree - each using slightly different data-cleaning conventions) into one unified `.Rmd` with a single, consistent data pipeline and a single train/test split, so all three models are compared fairly on identical data.
- Replaced a hand-picked, unexplained 13-column drop list (used in the original files, labeled "zero-variance columns" though several of the dropped columns were not actually zero-variance) with `caret::nearZeroVar()` - a standard, self-documenting function with an explicit, reproducible criterion.
- Removed all institutional identifiers, point-value language, and prompt-answer formatting; rewrote the narrative as a business-framed case study.
- The entire `.Rmd` was rendered end-to-end (`rmarkdown::render(..., output_format = "github_document")`) - every number in the README and every image in `images/` is a real, reproducible output, not a placeholder.
- No personal identifiers or collaborator names were present in any of the source files.
