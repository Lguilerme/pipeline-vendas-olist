import sqlite3
import logging
import pickle
import pandas as pd
import datetime
from pathlib import Path

logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info('Etapa 6 iniciada: geração do relatório final')

DB_PATH      = Path('db/olist.db')
AVAL_DIR     = Path('output/avaliacao')
RELATORIO    = Path('output/relatorio_final.csv')

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql('SELECT * FROM pedidos_limpos', conn)
conn.close()
df_entregues = df[df['order_delivered_customer_date'].notna()].copy()

with open(AVAL_DIR / 'metricas.pkl', 'rb') as f:
    metricas = pickle.load(f)

# Estatísticas gerais
total_pedidos   = len(df)
total_entregues = len(df_entregues)
taxa_atraso     = df_entregues['atrasou'].mean() * 100
ticket_medio    = df_entregues['payment_value'].mean()
estado_top      = df_entregues['customer_state'].value_counts().idxmax()

relatorio = pd.DataFrame([{
    'data_geracao':            datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'total_pedidos':           total_pedidos,
    'total_entregues':         total_entregues,
    'taxa_atraso_pct':         round(taxa_atraso, 2),
    'ticket_medio':            round(ticket_medio, 2),
    'estado_com_mais_pedidos': estado_top,
    'modelo_atraso_auc':       round(metricas['classificacao_auc'], 4),
    'modelo_frete_mae':        round(metricas['regressao_mae'], 2),
    'modelo_frete_r2':         round(metricas['regressao_r2'], 4),
}])

relatorio.to_csv(RELATORIO, index=False)
logging.info(f'Relatório salvo em {RELATORIO}')

print('=== Relatório final ===')
print(relatorio.T)  # transposto para leitura mais fácil no terminal
print(f'\nRelatório salvo em: {RELATORIO}')

logging.info('Etapa 6 concluída com sucesso')
print('\nPipeline completo finalizado com sucesso!')