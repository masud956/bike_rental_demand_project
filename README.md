# Bike Rental Demand Prediction (Statistics for Data Science)

A beginner-friendly Python project predicting hourly bike rental demand using the **UCI Bike Sharing Dataset** (Capital Bikeshare, Washington, D.C., 2011–2012).

## Team Members

* [@masud956](https://github.com/masud956)
* Samina — [@Samina-Tishi](https://github.com/Samina-Tishi)
* Mobasura — [@MReshma24402](https://github.com/MReshma24402)

## Models Included (5 Models)

1. **Simple Linear Regression** (`temp` only — baseline)

2. **Multiple Linear Regression (OLS)** (with F-test, p-values, 95% confidence intervals, and VIF check)

3. **Ridge Regression**

4. **LASSO Regression**

5. **Random Forest Regressor**

## How to Run in VS Code on Mac

1. **Create a project folder** on your Mac and place `bike_demand_prediction.py` and `requirements.txt` inside it.

2. **Open the folder in VS Code**, then open the integrated terminal (`Ctrl + ~` or `Terminal > New Terminal`).

3. **Create and activate a virtual environment** (recommended):

   ```
   python3 -m venv venv
   source venv/bin/activate
   
   ```

4. **Install the required packages**:

   ```
   pip install -r requirements.txt
   
   ```

5. **Run the project**:

   ```
   python3 bike_demand_prediction.py
   
   ```

## Where Your Outputs Will Appear

After running the command, the script automatically creates these folders inside your project directory:

* `data/hour.csv` — Automatically downloaded UCI dataset.

* `outputs/model_comparison.csv` — $R^2$, RMSE, and MAE for all 5 models.

* `outputs/vif_table.csv` — Variance Inflation Factor (VIF) table for multicollinearity.

* `outputs/ols_summary.txt` — Full OLS statistical table (F-test, p-values, 95% CI).

* `outputs/figures/` — 6 colorful, labeled PNG graphs ready for your report/slides.

## Dataset Attribution

Fanaee-T, H., & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, 1–15. [UCI Bike Sharing Dataset](https://www.google.com/search?q=https%3A%2F%2Farchive.ics.uci.edu%2Fdataset%2F275%2Fbike-sharing-dataset).