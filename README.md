# Detecção de Fraude em Transações de Cartão de Crédito

Projeto desenvolvido no desafio de Machine Learning da Digital Innovation One (DIO), focado na detecção de fraudes em transações reais de cartão de crédito em um cenário de forte desbalanceamento de classes.

## 1. O Problema e o Desbalanceamento

A base `creditcard.csv` contém **284.807 transações** (divididas em **227.845** no treino e **56.962** no teste, com **98** fraudes reais no conjunto de teste):
* **Classe 0 (Normal):** 284.315 transações (**99,83%**)
* **Classe 1 (Fraude):** 492 transações (**0,17%**)

Como as fraudes representam apenas **0,17%** dos dados, a **acurácia engana** (um modelo que previsse "não é fraude" para todas as transações alcançaria quase 99,83% de acurácia, mas perderia todas as fraudes). Por isso, o foco da avaliação está na **classe de fraude (`1`)**, acompanhando **Recall**, **Precisão** e **F1-Score**.

## 2. Preparação dos Dados

Os dados são carregados diretamente da URL oficial via `pandas.read_csv()` (sem envio do arquivo `.csv` para o GitHub, devido ao limite de tamanho). As etapas aplicadas foram:
* Criação de `Log_Amount` com `np.log1p(Amount)` para reduzir a assimetria dos valores monetários.
* Padronização das variáveis numéricas com `StandardScaler` do `scikit-learn`.
* Divisão em treino e teste com `train_test_split(..., stratify=y)` mantendo a proporção de fraudes (`0.0017`).
* Uso de `Pipeline` integrado ao `GridSearchCV` (otimizando `scoring='recall'`) para evitar vazamento de dados durante a validação cruzada.

## 3. Comparação de Modelos (Classe de Fraude - 1)

Resultados obtidos no conjunto de teste para a classe minoritária (`1`):

| Modelo | Precisão | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.83 | 0.63 | 0.72 |
| Random Forest (`class_weight='balanced'`) | 0.96 | 0.74 | 0.84 |
| XGBoost (limiar 0.5) | 0.50 | 0.85 | 0.63 |

* **Curvas de Avaliação (XGBoost):** obteve **AUC = 0.98** na Curva ROC e **AP = 0.84** na Curva Precision-Recall, mantendo precisão alta até próximo de 0,80 de recall antes de cair em faixas maiores de recall.
* **Pipeline + GridSearchCV (`XGBClassifier`):** melhores parâmetros encontrados foram `{'xgb__learning_rate': 0.05, 'xgb__max_depth': 3, 'xgb__n_estimators': 100}`, alcançando **0.8782** de recall médio na validação cruzada.

## 4. Limiar de Decisão e Explicabilidade (SHAP)

* **Ajuste de limiar no modelo do Pipeline (`GridSearchCV`):**
  * **Limiar 0.5:** Precisão `0.1024` | Recall `0.8980` | F1-Score `0.1839`
  * **Limiar 0.3:** Precisão `0.0443` | Recall `0.9286` | F1-Score `0.0845`
  * Reduzir o limiar de `0.5` para `0.3` elevou o **recall para 92,86%**, capturando mais fraudes reais, mas reduziu bastante a precisão (gerando mais falsos positivos).
* **SHAP:** as variáveis com maior impacto no modelo foram **`V14`**, **`V4`**, **`V10`** e **`V12`**, com valores baixos de `V14` e `V10` e valores elevados de `V4` puxando as previsões em direção à classe de fraude.

## 5. O que Mudei em Relação às Aulas

* Execução dos blocos em etapas no VS Code para evitar travamentos de memória e processamento.
* Comparação direta entre os limiares `0.5` e `0.3` no modelo ajustado via `GridSearchCV` com foco em `recall`, além da geração da amostra do SHAP para rodar com fluidez.

## 6. Como Executar

1. Abra o arquivo do projeto no ambiente Python (VS Code ou Google Colab).
2. Execute os blocos em sequência; o dataset é carregado automaticamente pela URL do TensorFlow.