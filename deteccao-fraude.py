import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# URL direta do dataset fornecida no desafio
url = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'

# Lendo o arquivo CSV diretamente para um DataFrame do pandas
df = pd.read_csv(url)

# Visualizando as primeiras 5 linhas para entender a estrutura
print(df.head())


# Verificando a proporção absoluta e percentual das classes
print('Contagem absoluta:')
print(df['Class'].value_counts())

print('\nProporção percentual:')
print(df['Class'].value_counts(normalize=True) * 100)


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Transformando o Amount com log1p para lidar com assimetria
df['Log_Amount'] = np.log1p(df['Amount'])

# Removendo a coluna Amount original e a Time (opcional, mas vamos manter Time ou usar Log_Amount)
X = df.drop(columns=['Class', 'Amount'])
y = df['Class']

# 2. Padronizando as variáveis numéricas restantes (Time e Log_Amount)
scaler = StandardScaler()
X[['Time', 'Log_Amount']] = scaler.fit_transform(X[['Time', 'Log_Amount']])

# 3. Separando em treino e teste COM ESTRATIFICAÇÃO (mantém a proporção de fraudes em ambos)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f'Tamanho do conjunto de treino: {X_train.shape}')
print(f'Tamanho do conjunto de teste: {X_test.shape}')
print(
    'Proporção de fraudes no treino:'
    f' {y_train.mean():.4f}'
)  # Deve ficar em torno de 0.0017


from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

# Criando e treinando o modelo de Regressão Logística
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)

# Fazendo previsões no conjunto de teste
y_pred_lr = lr_model.predict(X_test)

# Avaliando os resultados focando na classe de fraude (1)
print('Relatório de Classificação - Regressão Logística:')
print(classification_report(y_test, y_pred_lr))


from sklearn.ensemble import RandomForestClassifier

# Criando o Random Forest dando mais peso para a classe minoritária (fraude)
rf_model = RandomForestClassifier(
    n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1
)

# Treinando
rf_model.fit(X_train, y_train)

# Prevendo
y_pred_rf = rf_model.predict(X_test)

# Avaliando
print('Relatório de Classificação - Random Forest:')
print(classification_report(y_test, y_pred_rf))


from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
)
from xgboost import XGBClassifier

# Calculando o peso da classe minoritária no treino (normais / fraudes)
neg, pos = np.bincount(y_train)
scale_pos_weight = neg / pos

# Treinando o XGBoost
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train)

# Probabilidades da classe 1 (fraude) e previsão padrão (limiar 0.5)
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
y_pred_xgb = (y_proba_xgb >= 0.5).astype(int)

print('Relatório de Classificação - XGBoost (limiar 0.5):')
print(classification_report(y_test, y_pred_xgb))

# Plotando Curva ROC e Curva Precision-Recall lado a lado
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

RocCurveDisplay.from_predictions(
    y_test, y_proba_xgb, ax=axes[0], name='XGBoost'
)
axes[0].set_title('Curva ROC')

PrecisionRecallDisplay.from_predictions(
    y_test, y_proba_xgb, ax=axes[1], name='XGBoost'
)
axes[1].set_title('Curva Precision-Recall')

plt.tight_layout()
plt.show()


from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Recriando X e y sem pré-escalonar fora do pipeline (evita vazamento na CV)
X_raw = df.drop(columns=['Class', 'Amount'])
y_raw = df['Class']

X_tr, X_te, y_tr, y_te = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)

# Pipeline com padronização + XGBoost
pipe_xgb = Pipeline([
    ('scaler', StandardScaler()),
    (
        'xgb',
        XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
        ),
    ),
])

# Grade enxuta para rodar em tempo razoável no Colab
param_grid = {
    'xgb__max_depth': [3, 5],
    'xgb__learning_rate': [0.05, 0.1],
    'xgb__n_estimators': [100, 150],
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipe_xgb,
    param_grid=param_grid,
    scoring='recall',  # Otimizando pelo recall da classe de fraude
    cv=cv,
    n_jobs=-1,
)

grid.fit(X_tr, y_tr)
print('Melhores parâmetros:', grid.best_params_)
print(f'Melhor Recall na validação cruzada: {grid.best_score_:.4f}')

# Comparando limiar 0.5 vs limiar 0.3 no conjunto de teste
probas_te = grid.predict_proba(X_te)[:, 1]

for limiar in [0.5, 0.3]:
  preds = (probas_te >= limiar).astype(int)
  print(f'\n--- Limiar {limiar} ---')
  print(f'Precisão (classe 1): {precision_score(y_te, preds):.4f}')
  print(f'Recall (classe 1):   {recall_score(y_te, preds):.4f}')
  print(f'F1-Score (classe 1): {f1_score(y_te, preds):.4f}')


  # Se estiver no Google Colab e o shap não vier instalado, descomente a linha abaixo:
# !pip install -q shap

import shap

best_pipe = grid.best_estimator_
scaler_fitted = best_pipe.named_steps['scaler']
xgb_fitted = best_pipe.named_steps['xgb']

# Aplicando o mesmo scaler treinado em uma amostra de teste
X_te_sample = X_te.sample(n=2000, random_state=42)
X_te_scaled = pd.DataFrame(
    scaler_fitted.transform(X_te_sample),
    columns=X_te_sample.columns,
    index=X_te_sample.index,
)

# TreeExplainer é rápido e específico para modelos baseados em árvores
explainer = shap.TreeExplainer(xgb_fitted)
shap_values = explainer.shap_values(X_te_scaled)

# Gráfico de resumo (beeswarm) mostrando importância e direção do impacto
shap.summary_plot(shap_values, X_te_scaled)