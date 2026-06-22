import sqlite3
import logging
import requests
import pandas as pd
from pathlib import Path

logging.basicConfig(
    filename = 'coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s')
logging.info('Iniciando o processo de coleta de dados')

#caminhos
caminho_csv = Path('data')
caminho_banco = Path('db/olist.db')
caminho_banco.parent.mkdir(exist_ok=True)

#conexão com o SQLite
conexao = sqlite3.connect(caminho_banco)
cursor = conexao.cursor()
logging.info('Conexão com o banco de dados {caminho_banco} estabelecida')
#criação da tabela
def carregar_dados_csv(nome_arquivo: str, nome_tabela: str):
    caminho = caminho_csv / nome_arquivo
    logging.info(f'Carregando dados do arquivo {caminho}')

    df = pd.read_csv(caminho)
    df.to_sql(nome_tabela, conexao, if_exists='replace', index=False)
    logging.info(f'Dados carregados com sucesso na tabela {nome_tabela}, total de {len(df)} registros')
    print(f' {nome_tabela} : {len(df)} registros')

arquivos = {
    'olist_customers_dataset.csv': 'clientes',
    'olist_orders_dataset.csv': 'pedidos',
    'olist_order_items_dataset.csv': 'itens_pedido',
    'olist_products_dataset.csv': 'produtos',
    'olist_sellers_dataset.csv': 'vendedores',
    'olist_order_payments_dataset.csv': 'pagamentos',
    'olist_order_reviews_dataset.csv': 'avaliacoes',
    'product_category_name_translation.csv': 'categorias_traducao'
}

print('\n---------- Carregando CSVs para o SQLite ----------')
for arquivo, tabela in arquivos.items():
    carregar_dados_csv(arquivo, tabela)

# Enriquece os dados de clientes com nome completo do estado e região
print('\n---------- Buscando dados de estados via API do IBGE ----------')
#API externa: estados brasileiros via IBGE
try:
    url = 'https://servicodados.ibge.gov.br/api/v1/localidades/estados'
    resposta = requests.get(url, timeout=10)
    resposta.raise_for_status()  # lança erro se status != 200

    estados_raw = resposta.json()

    df_estados = pd.DataFrame([{
        'sigla':  e['sigla'],
        'nome':   e['nome'],
        'regiao': e['regiao']['nome']
    } for e in estados_raw])

    df_estados.to_sql('estados', conexao, if_exists='replace', index=False)
    logging.info(f'API IBGE: {len(df_estados)} estados carregados')
    print(f'  estados: {len(df_estados)} registros via API')

except requests.exceptions.RequestException as e:
    logging.warning(f'API IBGE indisponível: {e}. Continuando sem dados de estados.')
    print(f'  Aviso: API IBGE indisponível. Etapa continua sem dados de região.')

# Verificação básica
print('\n---------- Verificação das tabelas criadas ----------')
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tabelas = cursor.fetchall()

for (nome,) in tabelas:
    cursor.execute(f'SELECT COUNT(*) FROM {nome}')
    total = cursor.fetchone()[0]
    print(f'  {nome}: {total:,} registros')
    
conexao.commit()
conexao.close()
logging.info('Processo de coleta de dados concluído com sucesso')
print('\nProcesso de coleta de dados concluído com sucesso. Banco salvo em:', caminho_banco)
