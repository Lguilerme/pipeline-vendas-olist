import sqlite3
import logging
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, roc_auc_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info('Etapa 4 iniciada: modelagem')

DB_PATH    = Path('db/olist.db')
OUTPUT_DIR = Path('output/modelos')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql('SELECT * FROM pedidos_limpos', conn)
conn.close()

# Só pedidos efetivamente entregues fazem sentido para prever atraso
df = df[df['order_delivered_customer_date'].notna()].copy()
logging.info(f'Dados carregados para modelagem: {df.shape}')
print(f'Dados para modelagem: {df.shape}')

# MODELO 1 — Classificação: o pedido vai atrasar?
print('\n=== Modelo 1: Classificação de atraso ===')
logging.info('Modelo 1: classificação de atraso (RandomForest + XGBoost)')

# Features disponíveis ANTES da entrega acontecer, na base já existe a informação, mas não considerei para validar a previsão do modelo
features_atraso = [
    'payment_value', 'payment_installments', 'pagamento_log',
    'customer_state', 'payment_type'
]

df_cls = df[features_atraso + ['atrasou']].dropna()

# Variáveis categóricas → dummies
X = pd.get_dummies(df_cls[features_atraso], drop_first=True)
y = df_cls['atrasou']

print(f'Taxa de atraso na base: {y.mean()*100:.1f}%')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Balanceamento
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
logging.info(f'SMOTE aplicado: {len(X_train)} → {len(X_resampled)} amostras de treino')

# RandomForest com class_weight balanceado
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_resampled, y_resampled)
y_rf_pred  = rf_model.predict(X_test)
y_rf_probs = rf_model.predict_proba(X_test)[:, 1]

print('\n--- RandomForest ---')
print(classification_report(y_test, y_rf_pred))
auc_rf = roc_auc_score(y_test, y_rf_probs)
print(f'ROC AUC: {auc_rf:.4f}')
logging.info(f'RandomForest ROC AUC: {auc_rf:.4f}')

# XGBoost — segundo modelo para comparação
xgb_model = XGBClassifier(
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    eval_metric='logloss',
    random_state=42
)
xgb_model.fit(X_resampled, y_resampled)
y_xgb_pred  = xgb_model.predict(X_test)
y_xgb_probs = xgb_model.predict_proba(X_test)[:, 1]

print('\n--- XGBoost ---')
print(classification_report(y_test, y_xgb_pred))
auc_xgb = roc_auc_score(y_test, y_xgb_probs)
print(f'ROC AUC: {auc_xgb:.4f}')
logging.info(f'XGBoost ROC AUC: {auc_xgb:.4f}')

# Importância das variáveis

nomes_legíveis = {
    'customer_state_MA': 'Estado: MA',
    'customer_state_RJ': 'Estado: RJ',
    'customer_state_AL': 'Estado: AL',
    'customer_state_PA': 'Estado: PA',
    'customer_state_CE': 'Estado: CE',
    'customer_state_PI': 'Estado: PI',
    'customer_state_SE': 'Estado: SE',
    'customer_state_PE': 'Estado: PE',
    'customer_state_PB': 'Estado: PB',
    'payment_installments': 'Nº de parcelas',
    'payment_value':        'Valor do pagamento',
    'pagamento_log':        'Valor do pagamento (log)',
    'payment_type_credit_card': 'Pagamento: crédito',
    'payment_type_boleto':      'Pagamento: boleto',
    'payment_type_debit_card':  'Pagamento: débito',
}

importancias = pd.Series(xgb_model.feature_importances_, index=X.columns)
importancias = importancias.sort_values(ascending=False).head(10)

importancias.index = [nomes_legíveis.get(i, i) for i in importancias.index]

plt.figure(figsize=(8, 5))
importancias.plot(kind='barh', color='#1D9E75')
plt.title('Top 10 variáveis mais importantes — previsão de atraso')
plt.xlabel('Importância')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'importancia_features_atraso.png', dpi=120)
plt.close()

# Escolhe o melhor modelo entre os dois pelo AUC
melhor_modelo = rf_model if auc_rf >= auc_xgb else xgb_model
melhor_nome   = 'RandomForest' if auc_rf >= auc_xgb else 'XGBoost'
print(f'\nMelhor modelo: {melhor_nome} (AUC = {max(auc_rf, auc_xgb):.4f})')
logging.info(f'Melhor modelo de classificação: {melhor_nome}')

with open(OUTPUT_DIR / 'modelo_atraso.pkl', 'wb') as f:
    pickle.dump({'modelo': melhor_modelo, 'colunas': X.columns.tolist()}, f)

# MODELO 2 — Regressão: qual será o valor do pagamento?
print('\n=== Modelo 2: Regressão do valor de pagamento ===')
logging.info('Modelo 2: regressão linear do valor de pagamento')

features_valor = [
    'payment_installments', 'dias_para_entrega',
    'customer_state', 'payment_type'
]

df_reg = df[features_valor + ['payment_value']].dropna()
df_reg = df_reg[df_reg['payment_value'] > 0]  # remove valores inválidos

X = pd.get_dummies(df_reg[features_valor], drop_first=True)
y = df_reg['payment_value']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)
y_pred = reg_model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f'MAE:  {mae:.2f}')
print(f'RMSE: {rmse:.2f}')
print(f'R²:   {r2:.4f}')
logging.info(f'Regressão — MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}')

# Gráfico de resíduos
residuos = y_test - y_pred

plt.figure(figsize=(6, 5))
plt.scatter(y_pred, residuos, alpha=0.3, s=10)
plt.axhline(y=0, color='red')
plt.xlabel('Valores preditos (R$)')
plt.ylabel('Resíduos')
plt.title('Resíduos vs valores preditos — valor de pagamento')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'residuos_valor_pagamento.png', dpi=120)
plt.close()
print('Gráfico de resíduos salvo.')

with open(OUTPUT_DIR / 'modelo_frete.pkl', 'wb') as f:
    pickle.dump({'modelo': reg_model, 'colunas': X.columns.tolist()}, f)

logging.info('Etapa 4 concluída com sucesso')
print(f'\nModelos salvos em: {OUTPUT_DIR}')