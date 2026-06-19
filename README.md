# Perceptron

Trabalho desenvolvido para a disciplina de **Machine Learning**, com o objetivo de implementar um **Perceptron** do zero, sem o uso de bibliotecas de Machine Learning (como `scikit-learn`), apenas com `numpy`.

O modelo é treinado e testado em três datasets diferentes, sendo dois deles com duas features (permitindo visualização gráfica da fronteira de decisão) e um terceiro com dez features.

## Estrutura do projeto

```
.
├── Perceptron.ipynb       # Implementação do Perceptron do zero
├── train_dataset1.csv      # Dados de treino - dataset 1 (2 features)
├── test_dataset1.csv       # Dados de teste - dataset 1 (2 features)
├── train_dataset2.csv      # Dados de treino - dataset 2 (2 features)
├── test_dataset2.csv       # Dados de teste - dataset 2 (2 features)
├── train_dataset3.csv      # Dados de treino - dataset 3 (10 features)
└── test_dataset3.csv       # Dados de teste - dataset 3 (10 features)
```

## Notebook

### `Perceptron.ipynb`

Implementação completa do algoritmo **Perceptron**, um classificador linear binário, dividida nas seguintes etapas:

#### 1. Carregamento dos dados
- Função `carregar_dados` para leitura manual de CSV com o módulo `csv` (usada como exemplo inicial)
- Nos treinamentos principais, os datasets são carregados com `np.loadtxt`, separando as colunas de features (X) e rótulo (y)
- Os rótulos são padronizados para os valores `-1` e `1`, como exige a regra de atualização do Perceptron

#### 2. Classe `Perceptron`
- **Inicialização dos pesos**, com três estratégias configuráveis (`weight_init`):
  - `random` — pesos aleatórios entre 0 e 1
  - `zeros` — pesos iniciados em zero
  - `normal` — pequenos valores de uma distribuição normal
- **`fit`** — treina o modelo: para cada amostra, calcula a combinação linear (`X . pesos + bias`), aplica a função de ativação `sign` e, em caso de erro de classificação, atualiza pesos e bias proporcionalmente à taxa de aprendizado (`learning_rate`). Possui parada antecipada caso uma época termine sem nenhum erro
- **`predict`** / **`predict2`** — geram as previsões do modelo já treinado; `predict2` também imprime um resumo da fase de teste
- **`_print_training_summary`** / **`predict_summary`** — exibem acurácia, desvio padrão dos pesos, número de épocas e pesos/bias finais
- **`plot_erro`** — plota a evolução da taxa de erro ao longo das épocas de treinamento

#### 3. Visualização da fronteira de decisão
- **`plot_decision_boundary`** — plota a fronteira de decisão aprendida pelo Perceptron sobre os dados (apenas para datasets com 2 features)
- **`plot_comparison`** — plota lado a lado a fronteira de decisão e a distribuição original dos dados, facilitando a comparação visual

#### 4. Treinamento e teste nos três datasets
- **Dataset 1** e **Dataset 2**: cada um com 2 features (`x1`, `x2`), permitindo visualizar a fronteira de decisão aprendida
- **Dataset 3**: com 10 features, usado para validar que o modelo também funciona em dimensões mais altas (sem visualização gráfica, já que a fronteira não pode ser plotada em 2D)
- Em todos os casos, o Perceptron é treinado com `learning_rate=0.1` e `n_epochs=100`, sendo avaliado separadamente nos conjuntos de treino e teste

## Tecnologias utilizadas

- Python 3
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- `csv` (módulo padrão do Python)

## Como executar

1. Clone o repositório:
   ```bash
   git clone https://github.com/seu-usuario/perceptron.git
   cd perceptron
   ```

2. Instale as dependências:
   ```bash
   pip install numpy matplotlib
   ```

3. Abra o notebook com Jupyter:
   ```bash
   jupyter notebook
   ```

4. Execute as células de `Perceptron.ipynb` em ordem.

> Os arquivos `train_dataset1.csv`, `test_dataset1.csv`, `train_dataset2.csv`, `test_dataset2.csv`, `train_dataset3.csv` e `test_dataset3.csv` precisam estar na mesma pasta do notebook para que a leitura dos dados funcione corretamente.

## Sobre os datasets

- **`train_dataset1.csv`** / **`test_dataset1.csv`** — 2 features (`x1`, `x2`) e rótulo binário (`label`), com 141 amostras de treino e 61 de teste
- **`train_dataset2.csv`** / **`test_dataset2.csv`** — 2 features (`x1`, `x2`) e rótulo binário (`label`), com 176 amostras de treino e 76 de teste
- **`train_dataset3.csv`** / **`test_dataset3.csv`** — 10 features (`x1` a `x10`) e rótulo binário (`label`), com 148 amostras de treino e 64 de teste

Todos os datasets são sintéticos, com valores numéricos contínuos como features e rótulo binário (`-1` ou `1`) como alvo da classificação.

## Observações

Este projeto tem fins didáticos, com foco em compreender o funcionamento do algoritmo Perceptron (combinação linear, função de ativação `sign` e regra de atualização dos pesos) implementando a lógica manualmente, em vez de utilizar bibliotecas prontas de Machine Learning. O uso de três datasets diferentes, incluindo um com mais de duas dimensões, evidencia tanto a capacidade quanto as limitações do Perceptron como classificador linear.
