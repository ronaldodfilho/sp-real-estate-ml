import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

COLUNAS = ["Size", "Rooms", "Condo", "Toilets", "Suites", "Parking"]


def separar_treino_teste(imoveis: pd.DataFrame):
    caracteristicas = imoveis[COLUNAS]
    preco = imoveis["Price"]
    return train_test_split(
        caracteristicas, preco, test_size=0.2, random_state=42
    )


def avaliar(preco_real, preco_previsto) -> dict:
    return {
        "mae": mean_absolute_error(preco_real, preco_previsto),
        "rmse": np.sqrt(mean_squared_error(preco_real, preco_previsto)),
        "r2": r2_score(preco_real, preco_previsto),
    }


def treinar_modelo_base(treino_x, treino_y, teste_x, teste_y) -> dict:
    modelo = LinearRegression()
    modelo.fit(treino_x, treino_y)
    metricas = avaliar(teste_y, modelo.predict(teste_x))
    metricas["coeficientes"] = modelo.coef_
    metricas["intercepto"] = modelo.intercept_
    return metricas


def comparar_modelos(treino_x, treino_y, teste_x, teste_y) -> pd.DataFrame:
    modelos = {
        "Linear Regression (Base)": LinearRegression(),
        "Bayesian Ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", BayesianRidge())]
        ),
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "Lasso": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Lasso(alpha=1.0, max_iter=10000)),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)),
            ]
        ),
        "Polynomial Degree 3": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Huber Regressor": Pipeline(
            [("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=1000))]
        ),
    }
    resultados = []
    for nome, modelo in modelos.items():
        modelo.fit(treino_x, treino_y)
        metricas = avaliar(teste_y, modelo.predict(teste_x))
        resultados.append(
            {
                "Modelo": nome,
                "MAE": metricas["mae"],
                "RMSE": metricas["rmse"],
                "R2": metricas["r2"],
            }
        )
    treino_constante = sm.add_constant(treino_x)
    teste_constante = sm.add_constant(teste_x)
    modelo_ols = sm.OLS(treino_y, treino_constante).fit()
    metricas = avaliar(teste_y, modelo_ols.predict(teste_constante))
    resultados.append(
        {
            "Modelo": "Statsmodels OLS",
            "MAE": metricas["mae"],
            "RMSE": metricas["rmse"],
            "R2": metricas["r2"],
        }
    )
    return pd.DataFrame(resultados).sort_values(by="R2", ascending=False)
