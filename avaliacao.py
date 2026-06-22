import sqlite3
import logging
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, mean_absolute_error, r2_score
)

logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info('Etapa 5 iniciada: avaliação dos modelos')

DB_PATH    = Path('db/olist.db')
MODEL_DIR  = Path('output/modelos')
OUTPUT_DIR = Path('output/avaliacao')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql('SELECT * FROM pedidos_limpos', conn)
conn.close()
df = df[df['order_delivered_customer_date'].notna()].copy()

# Avaliação do modelo de classificação (atraso)
print('=== Avaliação: modelo de atraso ===')
logging.info('Avaliando modelo de classificação')

with open(MODEL_DIR / 'modelo_atraso.pkl', 'rb') as f:
    pacote_cls = pickle.load(f)

modelo_cls = pacote_cls['modelo']
colunas_cls = pacote_cls['colunas']

features_atraso = ['payment_value', 'payment_installments', 'pagamento_log',
                    'customer_state', 'payment_type']

df_cls = df[features_atraso + ['atrasou']].dropna()
X = pd.get_dummies(df_cls[features_atraso], drop_first=True)
X = X.reindex(columns=colunas_cls, fill_value=0)  # garante mesmas colunas do treino
y = df_cls['atrasou']

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

y_pred  = modelo_cls.predict(X_test)
y_probs = modelo_cls.predict_proba(X_test)[:, 1]

# Matriz de confusão
plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True, fmt='d', cmap='Blues',
    xticklabels=['Não atrasou', 'Atrasou'],
    yticklabels=['Não atrasou', 'Atrasou']
)
plt.title('Matriz de confusão — previsão de atraso')
plt.xlabel('Predito')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '01_matriz_confusao.png', dpi=120)
plt.close()

# Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

 
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'Modelo (AUC = {auc:.3f})', color='#1D9E75', linewidth=2)
plt.plot([0, 1], [0, 1], '--', color='gray', label='Modelo aleatório')
plt.xlabel('Taxa de falsos positivos')
plt.ylabel('Taxa de verdadeiros positivos')
plt.title('Curva ROC — previsão de atraso')
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '02_curva_roc.png', dpi=120)
plt.close()

# Precision-Recall
precision, recall, _ = precision_recall_curve(y_test, y_probs)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, color='#534AB7', linewidth=2)
plt.xlabel('Recall (cobertura de atrasos detectados)')
plt.ylabel('Precision (acertos entre os alertas de atraso)')
plt.title('Curva Precision-Recall — previsão de atraso')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '03_precision_recall.png', dpi=120)
plt.close()

print(f'AUC: {auc:.4f}')
logging.info(f'Avaliação classificação — AUC: {auc:.4f}')
print('Gráficos de avaliação (classificação) salvos.')

# Avaliação do modelo de regressão (valor de pagamento)
print('\n=== Avaliação: modelo de valor de pagamento ===')
logging.info('Avaliando modelo de regressão')

with open(MODEL_DIR / 'modelo_frete.pkl', 'rb') as f:
    pacote_reg = pickle.load(f)

modelo_reg = pacote_reg['modelo']
colunas_reg = pacote_reg['colunas']

features_valor = ['payment_installments', 'dias_para_entrega',
                   'customer_state', 'payment_type']

df_reg = df[features_valor + ['payment_value']].dropna()
df_reg = df_reg[df_reg['payment_value'] > 0]

X = pd.get_dummies(df_reg[features_valor], drop_first=True)
X = X.reindex(columns=colunas_reg, fill_value=0)
y = df_reg['payment_value']

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_pred = modelo_reg.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

# Valores reais vs preditos
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, alpha=0.3, s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'red')
plt.xlabel('Valor real (R$)')
plt.ylabel('Valor predito (R$)')
plt.title('Valores reais vs preditos — pagamento')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '04_real_vs_predito.png', dpi=120)
plt.close()

print(f'MAE: {mae:.2f}')
print(f'R²:  {r2:.4f}')
logging.info(f'Avaliação regressão — MAE: {mae:.2f}, R²: {r2:.4f}')

metricas = {
    'classificacao_auc': auc,
    'regressao_mae': mae,
    'regressao_r2': r2,
}

with open(OUTPUT_DIR / 'metricas.pkl', 'wb') as f:
    pickle.dump(metricas, f)

logging.info('Etapa 5 concluída com sucesso')
print(f'\nGráficos e métricas salvos em: {OUTPUT_DIR}')