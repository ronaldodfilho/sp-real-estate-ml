# SP Real Estate ML - Prevendo Preços de Imóveis em São Paulo com Regressão Linear

[English version](README.md)

Estudo de Machine Learning que prevê o preço de venda de imóveis em São Paulo a partir de características como área, quartos, suítes, vagas de garagem e taxa de condomínio. O projeto combina análise exploratória de dados, uma regressão linear múltipla implementada do zero com álgebra linear e a comparação de oito modelos de regressão construídos com scikit-learn e statsmodels.

> **Contexto acadêmico:** este projeto foi produzido para a matéria de Machine Learning do curso de Engenharia de Software da [UNIALFA (Centro Universitário Alves Faria)](https://unialfa.com.br/). Ele reúne o trabalho desenvolvido nas Aulas 09 e 10 da disciplina.

## Funcionalidades

- Análise exploratória de imóveis de São Paulo, com recorte focado no bairro de Moema
- Visualizações 2D e 3D da relação entre área, quartos e preço
- Regressão linear múltipla implementada manualmente com a equação normal, `(XᵀX)⁻¹Xᵀy`, usando NumPy
- Análise de erro com MSE, RMSE e R² calculados passo a passo
- Separação treino/teste (80/20, `random_state=42`) sobre 6.412 imóveis anunciados para venda
- Comparação de oito modelos: Regressão Linear, OLS do statsmodels, Bayesian Ridge, Ridge, Lasso, ElasticNet, Regressão Polinomial (grau 3) e Huber Regressor
- Avaliação com MAE, RMSE e R², além de interpretação dos coeficientes e da razão RMSE/MAE como sinal de outliers

## Dataset

Os dados vêm do dataset do Kaggle [São Paulo Real Estate Sale/Rent — April 2019](https://www.kaggle.com/datasets/argonalyst/sao-paulo-real-estate-sale-rent-april-2019), incluído neste repositório como `data/imoveis.csv`. São 13.640 anúncios com 16 colunas, incluindo preço, área (`Size`), quartos, banheiros, suítes, vagas, bairro, tipo de negociação (venda/aluguel), tipo do imóvel e coordenadas geográficas. O programa filtra os 6.412 anúncios de venda.

## Resultados

Regressão linear base no conjunto de teste, usando `Size`, `Rooms`, `Condo`, `Toilets`, `Suites` e `Parking` como variáveis:

| Métrica | Valor |
| --- | ---: |
| R² | 0,707 |
| MAE | ~R$ 194,7 mil |
| RMSE | ~R$ 391,0 mil |

Os modelos lineares regularizados (Bayesian Ridge, Ridge e Lasso) tiveram desempenho praticamente igual ao modelo base, enquanto a Regressão Polinomial e o Huber melhoraram o MAE, mas pioraram RMSE e R² — sinal de overfitting e de sensibilidade a outliers de alto preço. Um próximo passo natural é aplicar one-hot encoding na coluna `District`, já que a localização tende a ser um fator forte no preço.

## Estrutura ## Estrutura do projeto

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

- `main.py` — ponto de entrada: carrega o dataset, imprime o resumo exploratório, roda a análise de Moema e a comparação de modelos.
- `regressao.py` — regressão linear múltipla manual com a equação normal e métricas de erro.
- `modelos.py` — separação treino/teste, modelo base e comparação dos oito modelos de regressão.
- `graficos.py` — gráficos 2D e 3D, salvos como PNG em `graficos/`.

## Como executar

Requisitos: Python 3.10+.

```bash
git clone https://github.com/ronaldodfilho/sp-real-estate-ml.git
cd sp-real-estate-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

O programa lê `data/imoveis.csv`, imprime o resumo exploratório, a regressão manual de Moema e a tabela de comparação de modelos, e salva os gráficos em `graficos/`.

## Tecnologias

- Python
- pandas e NumPy
- Matplotlib
- scikit-learn
- statsmodels

onaldo Dutra Filho**

- GitHub: [@ronaldodfilho](https://github.com/ronaldodfilho)
- LinkedIn: [Ronaldo Dutra Filho](https://www.linkedin.com/in/ronaldo-dutra-filho-98b1943a8)

## Licença

Este projeto está licenciado sob a Licença MIT. Veja [LICENSE](LICENSE) para mais detalhes.
