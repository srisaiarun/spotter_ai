# Spotter — Freight Rate Prediction

An end-to-end machine learning pipeline for predicting freight load rates using geographical, shipment-specific and temporal features.

Developed by **J. Sri Sai Arun** as part of the Spotter Machine Learning Engineer technical assessment.

## Project Overview

The objective is to estimate freight rates for 12,000 unseen loads using 48,000 historical labelled shipments. The solution also generates daily rate predictions for a fixed freight shipment throughout December 2025.

The pipeline emphasizes:

- Chronological validation and leakage prevention
- Robust data preprocessing
- Geographical generalization
- Feature engineering and ablation
- Comparative model evaluation
- Reproducible training and inference

## Final Results

| Evaluation | Records | MAE ($) | RMSE ($) | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| September validation | 4,670 | 98.54 | 612.40 | 4.10 | 0.8384 |
| October independent test | 4,853 | 103.25 | 646.08 | 4.89 | 0.8213 |
| Unseen-city holdout | 1,228 | 112.68 | 592.57 | 4.08 | 0.8486 |

The selected model achieved a 91.44% reduction in September MAE compared with the median baseline.

All 12,000 final predictions and 31 December predictions successfully passed the supplied submission-format validator.

## Dataset

- Labelled historical shipments: 48,000
- Unlabelled final validation shipments: 12,000
- Historical period: January–October 2025
- Final prediction period: November–December 2025
- Target variable: `posted_rate`
- Equipment types: Dry Van, Reefer and Flatbed

The original training and validation datasets are not redistributed in this repository. Place the supplied assessment files in the `data/` directory before running the pipeline.

## Exploratory Data Analysis

The exploratory analysis identified several important characteristics:

- Road distance has a strong positive correlation with freight rates.
- Equipment type influences freight pricing.
- Missing and negative shipment weights require preprocessing.
- The final validation dataset contains eight previously unseen cities.
- Approximately 12.18% of final validation routes are unseen during historical training.
- Extreme target values contribute to a challenging prediction distribution.

## Preprocessing

The preprocessing pipeline handles:

- Missing and invalid shipment weights
- Equipment-specific median weight imputation
- Missing-value indicators
- Date parsing
- Categorical normalization
- Geographical coordinate recovery using historical city mappings
- Consistent feature generation across training and inference

All learned preprocessing statistics are fitted exclusively on the corresponding training partition during evaluation.

## Feature Engineering

The initial core feature set contains 41 features, including:

- Pickup and delivery locations
- Equipment and route categories
- Road distance and logarithmic distance
- Shipment weight and weight per mile
- Haversine distance
- Road-to-geographical distance ratio
- Geographical midpoint
- Coordinate differences
- Calendar and cyclical weekday features

Feature ablation reduced the final input dimensionality to 33 features by removing eight annual and longer-term temporal features.

Market index and quote signal were excluded from the final model to maintain consistency with the fixed December prediction inputs and avoid reliance on signals whose future availability or provenance was uncertain.

## Validation Strategy

A chronological validation strategy was used instead of random splitting.

| Partition | Period | Records |
|---|---|---:|
| Initial training | January–August | 38,477 |
| Model selection | September | 4,670 |
| Independent testing | October | 4,853 |
| Final training | January–October | 48,000 |
| Submission predictions | November–December | 12,000 |

An additional geographical holdout experiment excluded eight historical cities from training and evaluated predictions on 1,228 September shipments involving those cities.

## Model Comparison

| Model | September MAE ($) |
|---|---:|
| Median baseline | 1,151.11 |
| Ridge regression | 193.34 |
| XGBoost | 146.61 |
| LightGBM | 139.15 |
| CatBoost with market features | 118.33 |
| CatBoost raw target | 113.92 |
| CatBoost log target | 113.65 |
| CatBoost rate per mile | 109.16 |
| Optimized CatBoost — No Annual | 98.54 |
| Top-three equal ensemble | 96.65 |

Although the ensemble achieved slightly lower MAE, the optimized single CatBoost model was selected because of its lower RMSE, smaller prediction bias, simpler deployment and reduced dependence on long-term calendar features.

## Final Model

- Algorithm: CatBoost Regressor
- Target: Freight rate per mile
- Loss function: RMSE
- Tree depth: 7
- Iterations: 183
- Learning rate: 0.05
- L2 regularization: 5
- Random seed: 42
- Final features: 33

The final freight rate is calculated by multiplying the predicted rate per mile by the shipment distance.

## Feature Importance

| Feature | Importance |
|---|---:|
| Equipment | 27.00% |
| Weight per mile | 17.42% |
| Log distance | 8.93% |
| Haversine distance | 6.63% |
| Midpoint latitude | 4.24% |

## December Prediction

The fixed shipment scenario consists of:

- Pickup: Lexington
- Delivery: Fort Wayne
- Distance: 360 miles
- Equipment: Dry Van
- Weight: 32,000 lbs
- Prediction dates: December 1–31, 2025

The predicted average freight rate is $828.20, corresponding to approximately $2.30 per mile.

Predictions range from $814.46 to $845.72 and exhibit recurring weekday variation.

![December 2025 Freight Rate Predictions](scorer_results/candidate_december.png)

## Project Structure

```text
spotter-freight-rate-prediction/
├── data/
├── models/
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── outputs/
├── reports/
├── scorer_results/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── evaluate.py
│   ├── train.py
│   ├── optimize.py
│   ├── final_evaluation.py
│   ├── final_train.py
│   └── predict.py
├── main.py
├── requirements.txt
├── score.py
├── test_pipeline.py
└── validation_predictions.csv
```

## Installation

Python 3.11 is recommended.

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the supplied assessment datasets at:

```text
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Reproduce the Complete Pipeline

```bash
python main.py --mode all
```

Alternatively, execute individual stages:

```bash
python test_pipeline.py
python -m src.train
python -m src.optimize
python -m src.final_evaluation
python -m src.final_train
python -m src.predict
```

## Validate the Submission

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The supplied scorer validates the required prediction files and generates the December chart.

Final accuracy on the private validation dataset is calculated by Spotter after submission.

## Submission Outputs

- `validation_predictions.csv`: 12,000 freight rate predictions
- `data/december_chart_inputs.csv`: 31 fixed-shipment predictions
- `scorer_results/candidate_december.png`: Official December chart

## Limitations

- RMSE remains considerably higher than MAE, indicating sensitivity to large prediction errors.
- The model may underestimate unusually high freight rates.
- The historical data covers less than one complete annual cycle.
- Geographical robustness was evaluated using one reproducible city holdout.
- December predictions represent learned patterns rather than verified future market conditions.
- Private validation accuracy is unavailable before submission.

## Technologies

Python, Pandas, NumPy, CatBoost, Scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn, Joblib and Jupyter.

## Author

**J. Sri Sai Arun**

B.Tech — Artificial Intelligence and Data Science

KLH University

[Portfolio](https://sas.klh.edu.in/srisaiarun)