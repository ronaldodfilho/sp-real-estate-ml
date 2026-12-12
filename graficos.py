from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def gerar_graficos(imoveis: pd.DataFrame, pasta: Path) -> list[Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    area = imoveis["Size"]
    quartos = imoveis["Rooms"]
    preco = imoveis["Price"]
    arquivos = []

    plt.figure()
    plt.scatter(area, preco)
    plt.xlabel("Área do imóvel em m²")
    plt.ylabel("Preço em R$")
    plt.title("Área x Preço dos Imóveis")
    caminho = pasta / "area_preco.png"
    plt.savefig(caminho)
    plt.close()
    arquivos.append(caminho)

    plt.figure()
    plt.scatter(quartos, preco)
    plt.xlabel("Quantidade de quartos")
    plt.ylabel("Preço em R$")
    plt.title("Quartos x Preço dos Imóveis")
    caminho = pasta / "quartos_preco.png"
    plt.savefig(caminho)
    plt.close()
    arquivos.append(caminho)

    plt.figure()
    dispersao = plt.scatter(area, preco, c=quartos)
    plt.xlabel("Área do imóvel em m²")
    plt.ylabel("Preço em R$")
    plt.title("Área x Preço dos Imóveis, colorido por número de quartos")
    plt.colorbar(dispersao, label="Quantidade de quartos")
    caminho = pasta / "area_preco_quartos.png"
    plt.savefig(caminho)
    plt.close()
    arquivos.append(caminho)

    figura = plt.figure()
    eixo = figura.add_subplot(111, projection="3d")
    eixo.scatter(area, quartos, preco)
    eixo.set_xlabel("Área do imóvel em m²")
    eixo.set_ylabel("Quantidade de quartos")
    eixo.set_zlabel("Preço em R$")
    eixo.set_title("Área, Quartos e Preço dos Imóveis")
    caminho = pasta / "area_quartos_preco_3d.png"
    figura.savefig(caminho)
    plt.close(figura)
    arquivos.append(caminho)

    return arquivos
