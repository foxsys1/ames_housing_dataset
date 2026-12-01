# ames_housing_dataset

Kaggle House Prices (Ames, Iowa), treated as a regression problem rather than a
leaderboard run. Target is `log1p(SalePrice)`, so the metric is RMSLE and a prediction
error of 0.11 means roughly 11% off in price terms.

**Best cross validated RMSLE: 0.114** (CatBoost, 5 folds).

## Cross validated results

Same folds, same preprocessor, every model tuned on its own grid:

| Model | Family | Mean RMSLE | Std |
| --- | --- | --- | --- |
| CatBoost | trees | **0.1135** | 0.0071 |
| Ridge | linear | 0.1182 | 0.0083 |
| LightGBM | trees | 0.1264 | 0.0049 |
| ExtraTrees | trees | 0.1286 | 0.0068 |
| XGBoost | trees | 0.1349 | 0.0080 |
| RandomForest | trees | 0.1362 | 0.0061 |
| Lasso | linear | 0.3993 | 0.0168 |
| ElasticNet | linear | 0.3993 | 0.0168 |

The last two rows are the useful failure. Both sit at 0.399, which is the standard
deviation of the log target itself, meaning they collapsed to predicting the mean.
A linear model that is not regularised in the right direction does nothing on 79
mostly categorical features. Ridge, with the one hot matrix in front of it, does fine.

The final submission averages the best tree model and the best linear model in log
space, then applies `expm1`.

## Feature engineering

Only a handful of new columns, each with a reason:

- `Total_SF` = `GrLivArea + TotalBsmtSF`, because floor area above and below grade is
  the same house.
- `Total_Bathrooms` = full plus half bathrooms, with half baths weighted 0.5.
- `AgeAtSale` = `YrSold - YearBuilt`.
- `GarageSFPerCar` = `GarageArea / GarageCars`, which separates a large garage from a
  garage that is large per car.
- `MSSubClass` cast to string, since the codes are labels, not quantities.

## Preprocessing

One `ColumnTransformer`, built as a function so the same object is reused for tuning,
final fitting and the submission:

| Group | Steps |
| --- | --- |
| Numeric | median impute, `StandardScaler` |
| Skewed numeric (18 columns with abs skew above 0.75) | median impute, `log1p`, `StandardScaler` |
| Ordinary categorical | most frequent impute, one hot |
| Categorical where null means absence (pool, alley, fence, basement, garage) | constant impute `"None"`, one hot |
| Ordinal (quality and condition scales) | most frequent impute, explicit category order |

The skewed column list is computed from the training data, not hardcoded.

## Method

1. Load train and test, add the engineered columns to both.
2. Split `SalePrice` off, `log1p` the target.
3. Build the preprocessor from the column type map.
4. `RandomizedSearchCV` (`n_iter=30`, `KFold(5, shuffle=True, random_state=42)`) over
   eight estimators across two families, trees and linear.
5. Keep the best configuration per family by validation RMSLE.
6. Average the family winners in log space, `expm1`, write `submission.csv`.

## Iterations, with the measured difference

- **First pass**: a single XGBoost model with `most_frequent` imputation everywhere,
  treating missing values as missing data. About 44% better than the `DummyRegressor`
  baseline that predicts the mean.
- **Second pass**: separate handling for columns where null means "this house does not
  have one" (no pool, no alley, no garage), following the Ames data dictionary. About
  1% improvement over the first pass. Small, but the right kind of small: the model stops
  being told that an absent pool is an unknown value.

## Error analysis

`cross_val_predict` on the full pipeline, then residuals plotted against predicted log
price and boxed by `OverallQual`. The largest absolute errors are consistently the
partial sale and the two very large homes on `GrLivArea`, which are the well known
outliers in this dataset. Documented in `high_analysis.csv` and `low_analysis.csv`
rather than silently dropped.

## Run it

```bash
pip install pandas numpy scikit-learn xgboost catboost lightgbm matplotlib seaborn
cd projects/ames_house_prices
jupyter notebook notebooks/module1ames.ipynb
```

`train.csv` and `test.csv` are gitignored. Download them from the Kaggle competition
and place them where the notebook loads them from, then run top to bottom.

## Layout

```
projects/ames_house_prices/
  notebooks/module1ames.ipynb    the pipeline
  notebooks/catboost_info/       training logs from the tuned run
  high_analysis.csv              highest error rows
  low_analysis.csv               cheapest predicted rows, sanity check
  submission.csv                 Kaggle format output
  README.md                      the iteration notes in short form
```

## Notes

- The `GarageSFPerCar` and `AgeAtSale` features were checked with scatter plots kept in
  `notebooks/`. `garage_vis.png` shows why dividing by car count matters.
- 0.1135 mean RMSLE with 0.0071 std means the differences between the top four trees are
  close to the noise floor. CatBoost wins, but not by a margin I would defend hard.


## Overview

Clean, structured implementation and documentation.
