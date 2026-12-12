import sys
from pathlib import Path

import pandas as pd

from graficos import gerar_graficos
from modelos import comparar_modelos, separar_treino_teste, treinar_modelo_base
from regressao import prever_preco, regressao_manual

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

CAMINHO_DADOS = Path("data/imoveis.csv")
PASTA_GRAFICOS = Path("graficos")


def carregar_imoveis() -> pd.DataFrame:
    return pd.read_csv(CAMINHO_DADOS)


def imprimir_resumo(imoveis: pd.DataFrame, vendas: pd.DataFrame) -> None:
    print(f"Imóveis no dataset: {len(imoveis)}")
    print(f"Colunas: {list(imoveis.columns)}")
    print(f"Imóveis de venda: {len(vendas)}")
    print(f"Bairros: {vendas['District'].nunique()}")
    print()
    print("Imóveis de venda por bairro (10 maiores):")
    print(vendas["District"].value_counts().head(10).to_string())
    print()


def executar_moema(vendas: pd.DataFrame) -> None:
    moema = vendas[vendas["District"] == "Moema/São Paulo"].copy()
    print(f"Moema: {len(moema)} imóveis de venda")
    print(moema[["Price", "Size", "Rooms", "Condo", "Suites", "Parking"]].head().to_string())
    print()
    arquivos = gerar_graficos(moema, PASTA_GRAFICOS)
    for arquivo in arquivos:
        print(f"Gráfico salvo: {arquivo}")
    print()
    resultado = regressao_manual(moema)
    print(f"Intercepto: {resultado['intercepto']:.2f}")
    print(f"Coeficiente de Size: {resultado['coeficiente_area']:.2f}")
    print(f"Coeficiente de Rooms: {resultado['coeficiente_quartos']:.2f}")
    print(
        "Equação da regressão: "
        f"Price = {resultado['intercepto']:.2f} "
        f"+ {resultado['coeficiente_area']:.2f} * Size "
        f"+ {resultado['coeficiente_quartos']:.2f} * Rooms"
    )
    area_nova = 160
    quartos_novo = 2
    preco_previsto = prever_preco(resultado, area_nova, quartos_novo)
    print(
        f"Preço previsto para um imóvel de {area_nova} m² e "
        f"{quartos_novo} quartos: R$ {preco_previsto:.2f}"
    )
    print(f"Média de Size: {resultado['media_area']:.2f}")
    print(f"Média de Rooms: {resultado['media_quartos']:.2f}")
    print(f"Média de Price: {resultado['media_preco']:.2f}")
    print(f"Erro Quadrático Médio: {resultado['mse']:.2f}")
    print(f"RMSE: {resultado['rmse']:.2f}")
    print(f"R²: {resultado['r2']:.6f}")
    print()


def executar_comparacao(vendas: pd.DataFrame) -> None:
    treino_x, teste_x, treino_y, teste_y = separar_treino_teste(vendas)
    base = treinar_modelo_base(treino_x, treino_y, teste_x, teste_y)
    print("Regressão linear base (todos os bairros):")
    print(f"MAE: {base['mae']:.2f}")
    print(f"RMSE: {base['rmse']:.2f}")
    print(f"R²: {base['r2']:.6f}")
    print(f"Coeficientes: {base['coeficientes']}")
    print(f"Intercepto: {base['intercepto']:.2f}")
    print(f"Diferença RMSE - MAE: {base['rmse'] - base['mae']:.2f}")
    print(f"Razão RMSE / MAE: {base['rmse'] / base['mae']:.6f}")
    print()
    comparacao = comparar_modelos(treino_x, treino_y, teste_x, teste_y)
    print("Comparação de modelos:")
    print(comparacao.to_string(index=False))


def main() -> None:
    imoveis = carregar_imoveis()
    vendas = imoveis[imoveis["Negotiation Type"] == "sale"].copy()
    imprimir_resumo(imoveis, vendas)
    executar_moema(vendas)
    executar_comparacao(vendas)


if __name__ == "__main__":
    main()
