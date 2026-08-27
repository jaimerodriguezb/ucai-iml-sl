# Review: `c1_w1.ipynb`

Lab 1 – Introduction to Machine Learning: Supervised Learning (California housing dataset: k-NN vs. linear regression, cross-validation to pick best *k*).

## Summary

The pipeline is coherent end-to-end and all visible test cells pass with sensible output:

- Linear regression baseline RMSE: **0.746**
- Tuned k-NN (best k=9) test RMSE: **1.050**

## Findings

### 1. Exercise 2 — gap not rounded (spec violation, likely fails hidden tests)

Cell `225ce389`:

```python
q2_income_value_gap = avg_q['Q4'] - avg_q['Q1']
```

The markdown explicitly asks for the value "rounded to three decimals." The visible assert doesn't check this, but the "hidden tests" comment suggests the autograder likely does.

**Fix:**

```python
q2_income_value_gap = round(avg_q['Q4'] - avg_q['Q1'], 3)
```

### 2. Exercise 7 — dead code

Cell `ddda0335`, inside `cross_val_knn`:

```python
for k in k_values:
    rmse = []          # never used, cross_val_score result is used instead
    knr = KNeighborsRegressor(n_neighbors=k)
    ...
```

The `rmse = []` line is leftover and unused. Also `mean_remse` is a typo for `mean_rmse` — harmless but worth cleaning up.

Everything else (train/test split, k-NN evaluator, linear regression baseline, best-*k* selection) looks correct and matches each exercise's spec.

---

## Q&A follow-up

### Why does `cross_val_knn` use `neg_mean_squared_error` scoring? Why negative? Is there another way to calculate RMSE?

`cross_val_score`'s convention is that higher score = better, since it's built to work generically with scorers used elsewhere for grid search / model selection (maximizing accuracy, R², etc.). Error metrics like MSE are the opposite — lower is better — so sklearn negates them (`neg_mean_squared_error`) to keep the "greater is better" convention consistent across all scorers. That's purely an API convention, not a math change: `-scores` gives you back the actual MSE values, which the notebook then square-roots.

Alternatives that avoid the manual sign flip:

1. **`neg_root_mean_squared_error`** — skips the manual `sqrt` step entirely:

   ```python
   scores = cross_val_score(knr, X_train, y_train, cv=kf, scoring='neg_root_mean_squared_error')
   mean_rmse = np.mean(-scores)
   ```

2. **`cross_val_predict`** + manual RMSE — get out-of-fold predictions and compute RMSE yourself, no sign juggling:

   ```python
   from sklearn.model_selection import cross_val_predict
   preds = cross_val_predict(knr, X_train, y_train, cv=kf)
   rmse = np.sqrt(mean_squared_error(y_train, preds))
   ```

   (Note: this gives one pooled RMSE across all folds, not a per-fold mean — slightly different from what the lab wants.)

For this exercise, the current `neg_mean_squared_error` + manual `sqrt` approach is fine and matches the per-fold-mean averaging the assignment expects — switching to `neg_root_mean_squared_error` would just drop the redundant sqrt-of-negated-mean step.

### Numeric example of `neg_mean_squared_error`

```
y_true = [3, 5, 7]
y_pred = [2, 5, 9]
```

Errors: `-1, 0, 2` → squared: `1, 0, 4` → **MSE = (1+0+4)/3 = 1.667**

- `mean_squared_error(y_true, y_pred)` → `1.667`
- `'neg_mean_squared_error'` scorer → **`-1.667`**

Comparing two k-NN models during cross-validation, `k=3` (MSE=1.667) vs `k=9` (MSE=0.8): model `k=9` is better (lower error), but if `cross_val_score` / `GridSearchCV` always picks the *highest* score (as it does for accuracy, R², etc.), it needs "lower is better" inverted for this metric. Instead of special-casing that, sklearn flips the sign:

| k | MSE | neg_mean_squared_error |
|---|-----|-------------------------|
| 3 | 1.667 | -1.667 |
| 9 | 0.8   | -0.8   |

Now **-0.8 > -1.667**, so "pick the highest score" logic correctly selects `k=9` — same answer, just expressed so every scorer in sklearn can be maximized uniformly. That's the entire reason for the negative sign: it's bookkeeping so `argmax` always means "best model," never "am I minimizing or maximizing this one."
