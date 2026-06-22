import sqlite3
import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Logging
logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info('Etapa 2 iniciada: limpeza e preparação dos dados')

DB_PATH = Path('db/olist.db')
conn    = sqlite3.connect(DB_PATH)

# Carrega as tabelas principais do banco 
# (leitura via SQL — une pedidos + clientes + pagamentos em um único DataFrame)
query = '''
    SELECT
        p.order_id,
        p.customer_id,
        p.order_status,
        p.order_purchase_timestamp,
        p.order_approved_at,
        p.order_delivered_carrier_date,
        p.order_delivered_customer_date,
        p.order_estimated_delivery_date,
        c.customer_state,
        c.customer_city,
        pg.payment_type,
        pg.payment_installments,
        pg.payment_value
    FROM pedidos p
    LEFT JOIN clientes c  ON p.customer_id = c.customer_id
    LEFT JOIN pagamentos pg ON p.order_id = pg.order_id
'''

df = pd.read_sql(query, conn)
logging.info(f'DataFrame carregado: {df.shape[0]} linhas, {df.shape[1]} colunas')
print(f'Dados carregados: {df.shape}')

# Função de diagnóstico
def diagnosticar(df: pd.DataFrame, nome: str = 'df'):
    print(f'\n=== Diagnóstico: {nome} ===')
    print(f'Shape: {df.shape}')
    nulos = df.isnull().sum()
    nulos = nulos[nulos > 0]
    if len(nulos):
        print('Colunas com nulos:')
        print(nulos)
    else:
        print('Sem valores nulos.')

diagnosticar(df, 'dados brutos')

# Tratamento dos valores nulos
logging.info('Passo 1: tratando valores nulos')

# Datas de entrega ausentes ficam como NaT
# Dimensões de produto: preenche com mediana
colunas_mediana = ['payment_installments', 'payment_value']
for col in colunas_mediana:
    if col in df.columns:
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        logging.info(f'  {col}: nulos preenchidos com mediana ({mediana:.2f})')

# Tipo de pagamento ausente → 'desconhecido'
df['payment_type'] = df['payment_type'].fillna('desconhecido')

print('Nulos tratados.')

# Tratamento dos tipos de dados
logging.info('Tratamento dos tipos de dados')

colunas_data = [
    'order_purchase_timestamp',
    'order_approved_at',
    'order_delivered_carrier_date',
    'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

for col in colunas_data:
    df[col] = pd.to_datetime(df[col], errors='coerce')
df['order_status']   = df['order_status'].astype('category')
df['payment_type']   = df['payment_type'].astype('category')
df['customer_state'] = df['customer_state'].astype('category')

logging.info('Tipos convertidos: datas → datetime, categorias → category')
print('Tipos convertidos.')

# Tratamento das features derivadas
logging.info('Tratamento das features derivadas')

# Dias entre compra e entrega efetiva
df['dias_para_entrega'] = (
    df['order_delivered_customer_date'] - df['order_purchase_timestamp']
).dt.days

# Dias de atraso em relação ao prazo prometido (negativo = adiantado)
df['dias_atraso'] = (
    df['order_delivered_customer_date'] - df['order_estimated_delivery_date']
).dt.days

# Flag binária: atrasou? (alvo principal do modelo de classificação)
df['atrasou'] = (df['dias_atraso'] > 0).astype(int)

# Frete normalizado min-max
valor_min = df['payment_value'].min()
valor_max = df['payment_value'].max()
df['pagamento_normalizado'] = (
    (df['payment_value'] - valor_min) / (valor_max - valor_min)
)

# Log do valor de pagamento
df['pagamento_log'] = np.log1p(df['payment_value'])

logging.info(
    f'Features criadas: dias_para_entrega, dias_atraso, atrasou, '
    f'pagamento_normalizado, pagamento_log'
)
print('Features criadas.')

# Diagnóstico final
diagnosticar(df, 'dados limpos')

taxa_atraso = df['atrasou'].mean() * 100
print(f'\nTaxa de atraso na base: {taxa_atraso:.1f}%')
logging.info(f'Taxa de atraso: {taxa_atraso:.1f}%')

# Salva tabela limpa de volta no banco
df.to_sql('pedidos_limpos', conn, if_exists='replace', index=False)
logging.info(f'Tabela "pedidos_limpos" salva: {len(df)} linhas')
print(f'\nTabela "pedidos_limpos" salva no banco com {len(df):,} linhas.')

conn.commit()
conn.close()
logging.info('Etapa 2 concluída com sucesso')
print('Limpeza finalizada.')