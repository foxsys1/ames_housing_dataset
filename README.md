# Ames Housing Price Prediction

Kaggle House Prices (Ames, Iowa) treated as a regression problem rather than a pure leaderboard run. Target is `log1p(SalePrice)`, so the metric is RMSLE and a validation RMSLE of ~0.114 means roughly 11.4% off in price terms.

**Best Cross-Validated RMSLE: 0.1135** (CatBoost, 5-fold CV).

---

## 1. Cross-Validated Results

Same folds, same preprocessor, every model tuned on its own grid:

| Model | Family | Mean RMSLE | Std | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **CatBoost** | trees | **0.1135** | 0.0071 | Best overall; handles categoricals natively |
| Ridge | linear | 0.1182 | 0.0083 | Very competitive once one-hot matrix is in front |
| LightGBM | trees | 0.1264 | 0.0049 | Fast baseline, missed subtle categorical splits |
| ExtraTrees | trees | 0.1286 | 0.0068 | Overfit slightly on noise features |
| XGBoost | trees | 0.1349 | 0.0080 | Baseline model; sensitive to one-hot sparsity |
| RandomForest | trees | 0.1362 | 0.0061 | Struggled with ordinal relationships |
| Lasso | linear | 0.3993 | 0.0168 | **Collapsed to mean prediction** |
| ElasticNet | linear | 0.3993 | 0.0168 | **Collapsed to mean prediction** |

The last two rows are the most useful failure in the project. Both sit at ~0.399, which is exactly the standard deviation of the log target itself, meaning they collapsed to predicting the mean and ignored the features entirely. A linear model with naive L1/L2 regularization doesn't work out of the box on 79 mostly-categorical features with high multicollinearity. Ridge (L2) with the one-hot matrix in front of it does fine.

The final submission averages the best tree model and the best linear model in log space, then applies `expm1`.

---

## 2. Feature Engineering & Experiments (From Commit History)

| Date / Commit | What Was Tried | Outcome / Lesson Learned |
| :--- | :--- | :--- |
| **Nov 8** | Handled nulls in categorical columns as `"None"` per the Ames data dictionary (e.g. no pool, no alley, no basement). | First real improvement. The model stopped treating "no pool" as an unknown/NaN value. |
| **Nov 10** | Engineered `Total_SF` (above + below grade), `Total_Bathrooms` (full + 0.5*half), `AgeAtSale` (`YrSold - YearBuilt`). | Small but consistent gains. `Total_SF` helped biggest. |
| **Nov 11** | Correlation matrix and mutual information scoring + scatter/boxplots. | Found `GarageArea` and `GarageCars` signal — engineered `GarageSFPerCar` (large garage vs large per-car). |
| **Nov 11-12** | K-Means clustering with elbow/silhouette to find `k`, then fed cluster labels + distances as features. | **Failed experiment (made it worse).** Clustering learned neighborhood-level noise rather than useful structure. Dropped it. |
| **Nov 14-15** | Added Lasso/Ridge/ElasticNet. Noticed linear models do poorly. | Removed outliers (the two huge `GrLivArea` partial sales). Validation improved, but submitting actually yielded *higher* error — clipping test bounds with train boundaries fixed this. |
| **Nov 15** | Clipped `X_test` using `X_train` boundaries. Created an ensemble of Lasso + XGBoost. | Significant improvement. `log1p` targets and clipping stopped linear models from extrapolating wildly. |
| **Nov 16** | Excluded `MSSubClass` from numeric, created a separate Log pipeline for skewed columns (abs skew > 0.75). | Even better. Let `StandardScaler` handle the log-transformed skewed features cleanly. |
| **Nov 16** | Tested LightGBM, CatBoost, and ElasticNet. | CatBoost + ElasticNet blend was best. Blended 50/50 in log space and submitted. |

---

## 3. Preprocessing Pipeline

One `ColumnTransformer` built as a function so it is reused for tuning, final fitting, and submission:

| Group | Steps |
| :--- | :--- |
| **Numeric** | Median impute + `StandardScaler` |
| **Skewed Numeric** (18 cols with abs skew > 0.75, computed from train only) | Median impute + `log1p` + `StandardScaler` |
| **Ordinary Categorical** | Most-frequent impute + OneHotEncoder |
| **Categorical where null = absence** (Pool, Alley, Fence, MasVnr, Basement, Garage) | Constant impute `"None"` + OneHotEncoder |
| **Ordinal** (quality and condition scales) | Most-frequent impute + explicit category ordering |

---

## 4. Error Analysis

Ran `cross_val_predict` on the full pipeline, then analyzed residuals against predicted log price and boxed by `OverallQual`. The largest absolute errors are consistently:
- The partial sale rows.
- The two very large homes on `GrLivArea`, which are the well-known outliers in this dataset.

Documented in `high_analysis.csv` and `low_analysis.csv` rather than silently dropped.

---

## 5. How to Run

```bash
pip install pandas numpy scikit-learn xgboost catboost lightgbm matplotlib seaborn
cd projects/ames_house_prices
jupyter notebook notebooks/module1ames.ipynb
```

*(Note: `train.csv` and `test.csv` are gitignored. Download from the Kaggle competition and place them where the notebook expects them).*
