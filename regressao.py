import numpy as np
import pandas as pd


def regressao_manual(imoveis: pd.DataFrame) -> dict:
    area = imoveis["Size"]
    quartos = imoveis["Rooms"]
    preco = imoveis["Price"]
    matriz = np.column_stack((np.ones(len(imoveis)), area, quartos))
    coeficientes = np.linalg.inv(matriz.T @ matriz) @ matriz.T @ preco
    intercepto = coeficientes[0]
    coeficiente_area = coeficientes[1]
    coeficiente_quartos = coeficientes[2]
    preco_previsto = intercepto + coeficiente_area * area + coeficiente_quartos * quartos
    erro = preco - preco_previsto
    mse = np.mean(erro**2)
    rmse = np.sqrt(mse)
    soma_residuos = np.sum((preco - preco_previsto) ** 2)
    soma_total = np.sum((preco - np.mean(preco)) ** 2)
    r2 = 1 - soma_residuos / soma_total
    return {
        "intercepto": intercepto,
        "coeficiente_area": coeficiente_area,
        "coeficiente_quartos": coeficiente_quartos,
        "media_area": np.mean(area),
        "media_quartos": np.mean(quartos),
        "media_preco": np.mean(preco),
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


def prever_preco(resultado: dict, area: float, quartos: int) -> float:
    return (
        resultado["intercepto"]
        + resultado["coeficiente_area"] * area
        + resultado["coeficiente_quartos"] * quartos
    )
