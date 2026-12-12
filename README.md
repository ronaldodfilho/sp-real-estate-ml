# SP Real Estate ML - Predicting São Paulo Property Prices with Linear Regression

[Versão em português](README.pt-BR.md)

A Machine Learning study that predicts São Paulo property sale prices from characteristics such as area, rooms, suites, parking spaces, and condominium fees. The project combines exploratory data analysis, a multiple linear regression implemented from scratch with linear algebra, and a comparison of eight regression models built with scikit-learn and statsmodels.

> **Academic context:** this project was produced for the Machine Learning course in the Software Engineering degree at [UNIALFA (Centro Universitário Alves Faria)](https://unialfa.com.br/). It brings together the work developed in Classes 09 and 10 of the course.

## Features

- Exploratory data analysis of São Paulo properties, with a focused cut for the Moema district
- 2D and 3D visualizations of the relationship between area, rooms, and price
- Multiple linear regression implemented manually with the normal equation, `(XᵀX)⁻¹Xᵀy`, using NumPy
- Error analysis with MSE, RMSE, and R² calculated step by step
- Train/test split (80/20, `random_state=42`) over 6,412 properties listed for sale
- Comparison of eight models: Linear Regression, Statsmodels OLS, Bayesian Ridge, Ridge, Lasso, ElasticNet, Polynomial Regression (degree 3), and Huber Regressor
- Evaluation with MAE, RMSE, and R², plus interpretation of coefficients and the RMSE/MAE ratio as an outlier signal

## Dataset

The data comes from the Kaggle dataset [São Paulo Real Estate Sale/Rent — April 2019](https://www.kaggle.com/datasets/argonalyst/sao-paulo-real-estate-sale-rent-april-2019), included in this repository as `data/imoveis.csv`. It contains 13,640 listings with 16 columns, including price, area (`Size`), rooms, toilets, suites, parking, district, negotiation type (sale/rent), property type, and geographic coordinates. The program filters the 6,412 listings marked for sale.

## Results

Baseline linear regression on the test set, using `Size`, `Rooms`, `Condo`, `Toilets`, `Suites`, and `Parking` as features:

| Metric | Value |
| --- | ---: |
| R² | 0.707 |
| MAE | ~R$ 194.7 thousand |
| RMSE | ~R$ 391.0 thousand |

The regularized linear models (Bayesian Ridge, Ridge, and Lasso) performed almost identically to the baseline, while Polynomial Regression and Huber improved MAE but worsened RMSE and R² — a sign of overfitting and sensitivity to high-priced outliers. A natural next step is one-hot encoding the `District` column, since location is expected to be a strong price driver.

## Project## Project structure

```text
sp-real-estate-ml/
├── data/
│   └── imoveis.csv
├── graficos.py
├── main.py
├── modelos.py
├── regressao.py
├── README.md
├── README.pt-BR.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

- `main.py` — entry point: loads the dataset, prints the exploratory summary, runs the Moema analysis and the model comparison.
- `regressao.py` — manual multiple linear regression with the normal equation and error metrics.
- `modelos.py` — train/test split, baseline model and comparison of the eight regression models.
- `graficos.py` — 2D and 3D charts, saved as PNG files in `graficos/`.

## Getting started

Requirements: Python 3.10+.

```bash
git clone https://github.com/ronaldodfilho/sp-real-estate-ml.git
cd sp-real-estate-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The program reads `data/imoveis.csv`, prints the exploratory summary, the manual regression for Moema and the model comparison table, and saves the charts in `graficos/`.

## Tech stack

- Python
- pandas and NumPy
- Matplotlib
- scikit-learn
- statsmodels


**Ronaldo Dutra Filho**

- GitHub: [@ronaldodfilho](https://github.com/ronaldodfilho)
- LinkedIn: [Ronaldo Dutra Filho](https://www.linkedin.com/in/ronaldo-dutra-filho-98b1943a8)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
