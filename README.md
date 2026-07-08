# 🎵 Previsão de Popularidade de Músicas — Spotify

Projeto de **Machine Learning supervisionado (regressão)** que investiga quais características sonoras e musicais estão associadas à popularidade de uma faixa no Spotify, e utiliza essas informações para construir modelos preditivos capazes de estimar essa popularidade (0–100).

---

## 📌 Visão Geral

|                       |                                                                                                           |
| --------------------- | --------------------------------------------------------------------------------------------------------- |
| **Tipo de problema**  | Regressão supervisionada                                                                                  |
| **Variável resposta** | `popularity` (0 a 100)                                                                                    |
| **Tamanho da base**   | ~114.000 faixas, 79.800 usadas no treino                                                                  |
| **Fonte dos dados**   | [Spotify Tracks Dataset — Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) |
| **Stack principal**   | Python, Pandas, NumPy, Scikit-learn, Seaborn/Matplotlib, Plotly                                           |

O objetivo é entender **quais fatores tornam uma música mais popular** — duração, dançabilidade, energia, presença vocal, gênero musical, colaborações entre artistas — e usar essas variáveis para treinar modelos preditivos comparando diferentes abordagens.

---

## 🗂️ Sobre a Base de Dados

A base reúne informações técnicas e perceptivas de faixas do Spotify, organizadas em quatro grandes grupos:

- **Identificação:** `track_id`, `track_name`, `album_name`, `artists`
- **Características gerais:** `duration_ms`, `explicit`, `track_genre`
- **Características sonoras:** `danceability`, `energy`, `loudness`, `tempo`
- **Características musicais:** `key`, `mode`, `time_signature`
- **Características de conteúdo:** `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`

---

## 🧹 Pipeline de Preparação dos Dados

1. **Split treino/teste** (70/30) antes de qualquer tratamento, para evitar vazamento de dados (_data leakage_)
2. **Tratamento de missings** — preenchimento por mediana (numéricas) e por categoria "Desconhecido" (texto)
3. **Remoção de colunas de índice** sem valor preditivo (`Unnamed: 0`, `Unnamed: 0.1`)
4. **Engenharia de variável** — criação de `is_collab` a partir do campo `artists`, identificando colaborações entre múltiplos artistas
5. **Remoção de colunas de altíssima cardinalidade** (`track_id`, `track_name`, `album_name`, `artists`), mantendo apenas `track_genre`
6. **Remoção de duplicatas** (4.274 registros)
7. **Tratamento de outliers via IQR**, com critério de capping para variáveis com baixa incidência de valores extremos (<1%)
8. **One-Hot Encoding** para variáveis categóricas (`key`, `time_signature`, `track_genre` agrupado)
9. **Criação de variáveis dummy** orientada por dados — testando diferentes pontos de corte (percentis) e comparando o poder explicativo de cada versão antes de decidir pela binarização (`acousticness`, `valence`, `energy`)
10. **Escalonamento (MinMaxScaler)** aplicado apenas às variáveis fora da escala 0–1 (`loudness`, `tempo`, `duration_log`)
11. **Análise de multicolinearidade** via matriz de correlação, com remoção de variáveis redundantes (`loudness`, `time_signature_4`)

> Em cada etapa, o `fit` é aplicado **somente no conjunto de treino**, e replicado (`transform`) no teste — garantindo um pipeline livre de vazamento de informação.

---

## 🤖 Modelos Testados

Todos os modelos foram otimizados via **GridSearchCV**, com seleção de hiperparâmetros baseada em validação cruzada.

| Modelo                       | Destaque da abordagem                                                                                                                                 |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Regressão Linear (Lasso)** | Regularização L1 usada como técnica de seleção automática de variáveis — coeficientes zerados foram removidos do dataset para os modelos seguintes    |
| **Árvore de Decisão**        | Busca por relações não lineares entre atributos e popularidade, com tuning de `max_depth`, `min_samples_leaf`, `min_samples_split` e `max_leaf_nodes` |
| **Floresta Aleatória**       | Combinação de múltiplas árvores para reduzir overfitting e variância, com análise de importância de variáveis                                         |
| **SGD Regressor**            | Testado com diferentes penalizações (L1, L2, Elastic Net) e estratégias de _learning rate_, visando eficiência em grandes volumes de dados            |

Cada modelo foi avaliado com métricas de regressão (R², MAE, RMSE) e comparado entre si — os resultados completos, gráficos e a discussão sobre qual abordagem se saiu melhor estão no notebook. 👀

### 🔍 Principais variáveis preditoras (Floresta Aleatória)

`duration_log` · `danceability` · `speechiness` · `tempo` · `liveness` · `instrumentalness`

A análise de dispersão (pairplot) reforça uma conclusão importante do projeto: **nenhuma métrica sonora isolada explica a popularidade de uma música** — o fenômeno resulta de uma combinação complexa de fatores, o que justifica o uso de modelos capazes de capturar interações não lineares entre variáveis.

---

## 🛠️ Tecnologias Utilizadas

- **Linguagem:** Python
- **Manipulação de dados:** Pandas, NumPy
- **Visualização:** Matplotlib, Seaborn, Plotly Express
- **Machine Learning:** Scikit-learn (`LinearRegression`, `Lasso`, `SGDRegressor`, `DecisionTreeRegressor`, `RandomForestRegressor`, `GridSearchCV`, `OneHotEncoder`, `MinMaxScaler`)
- **Ambiente:** Google Colab + Google Drive

---

## 🚀 Como Executar

```bash
# Clone o repositório
git clone <url-do-repositorio>

# Instale as dependências
pip install pandas numpy scikit-learn matplotlib seaborn plotly

# Execute o notebook
python projeto_spotify.py
```

> O projeto foi desenvolvido originalmente no Google Colab, como trabalho acadêmico, com a base de dados carregada via Google Drive.

---

## 📁 Estrutura do Projeto

```
.
├── projeto_spotify.py     # Script completo com análise e modelagem
├── README.md             # Este arquivo
└── data/
    └── dataset.csv        # Base de dados (Spotify Tracks Dataset)
```
