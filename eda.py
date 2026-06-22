import sqlite3
import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from pathlib import Path

logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info('Etapa 3 iniciada: análise exploratória de dados')

DB_PATH = Path('db/olist.db')
OUTPUT_DIR = Path('output/graficos')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql('SELECT * FROM pedidos_limpos', conn)
conn.close()

logging.info(f'Dados carregados para EDA: {df.shape}')
print(f'Dados carregados: {df.shape}')

# Remove pedidos sem entrega registrada (cancelados, etc.) só para a EDA
df_entregues = df[df['order_delivered_customer_date'].notna()].copy()
print(f'Pedidos entregues: {len(df_entregues)}')

nomes_colunas = {
    'payment_value':         'Valor pago (R$)',
    'payment_installments':  'Nº de parcelas',
    'dias_para_entrega':     'Dias para entrega',
    'dias_atraso':           'Dias de atraso',
    'atrasou':               'Atrasou (0/1)',
    'pagamento_normalizado': 'Valor pago (norm.)',
    'pagamento_log':         'Valor pago (log)',
}

# 1. Boxplot: atraso por estado
logging.info('Gerando gráfico 1: boxplot de atraso por estado')

top_estados = df_entregues['customer_state'].value_counts().head(10).index

plt.figure(figsize=(10, 6))
sns.boxplot(
    data=df_entregues[df_entregues['customer_state'].isin(top_estados)],
    x='customer_state',
    y='dias_atraso',
    order=top_estados
)
plt.axhline(y=0, color='red', linestyle='--', label='Prazo prometido')
plt.title('Distribuição do atraso de entrega por estado (top 10)')
plt.xlabel('Estado')
plt.ylabel('Dias de atraso (negativo = adiantado)')
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '01_atraso_por_estado.png', dpi=120)
plt.close()
print('  Gráfico 1 salvo: atraso por estado')


# 2. Barras: ticket médio por categoria
logging.info('Gerando gráfico 2: ticket médio por categoria')

conn = sqlite3.connect(DB_PATH)
df_itens = pd.read_sql('''
    SELECT oi.order_id, oi.price, p.product_category_name, t.product_category_name_english
    FROM itens_pedido oi
    LEFT JOIN produtos p ON oi.product_id = p.product_id
    LEFT JOIN categorias_traducao t ON p.product_category_name = t.product_category_name
''', conn)
conn.close()

traducao_categorias = {
    'health_beauty':                          'Beleza e Saúde',
    'computers_accessories':                  'Informática',
    'computers':                              'Computadores',
    'auto':                                   'Automotivo',
    'bed_bath_table':                         'Cama, Mesa e Banho',
    'furniture_decor':                        'Móveis e Decoração',
    'furniture_bedroom':                      'Móveis de Quarto',
    'furniture_living_room':                  'Sala de Estar',
    'kitchen_dining_laundry_garden_furniture':'Móveis para Cozinha/Jardim',
    'office_furniture':                       'Móveis de Escritório',
    'sports_leisure':                         'Esporte e Lazer',
    'housewares':                             'Utilidades Domésticas',
    'watches_gifts':                          'Relógios e Presentes',
    'telephony':                              'Telefonia',
    'fixed_telephony':                        'Telefonia Fixa',
    'garden_tools':                           'Ferramentas e Jardim',
    'toys':                                   'Brinquedos',
    'cool_stuff':                             'Produtos Diversos',
    'baby':                                   'Bebê',
    'electronics':                            'Eletrônicos',
    'stationery':                             'Papelaria',
    'small_appliances':                       'Pequenos Eletrodomésticos',
    'small_appliances_home_oven_and_coffee':  'Forno e Cafeteira',
    'home_appliances':                        'Eletrodomésticos',
    'home_appliances_2':                      'Eletrodomésticos',
    'home_confort':                           'Conforto do Lar',
    'home_construction':                      'Construção',
    'construction_tools_safety':              'Ferramentas de Segurança',
    'construction_tools_lights':              'Iluminação',
    'construction_tools_garden':              'Jardim e Construção',
    'musical_instruments':                    'Instrumentos Musicais',
    'music':                                  'Música',
    'air_conditioning':                       'Ar Condicionado',
    'agro_industry_and_commerce':             'Agro e Comércio',
    'food':                                   'Alimentos',
    'food_drink':                             'Alimentos e Bebidas',
    'drinks':                                 'Bebidas',
    'books_general_interest':                 'Livros',
    'books_technical':                        'Livros Técnicos',
    'books_imported':                         'Livros Importados',
    'fashion_bags_accessories':               'Bolsas e Acessórios',
    'fashion_male_clothing':                  'Moda Masculina',
    'fashion_female_clothing':                'Moda Feminina',
    'fashion_shoes':                          'Calçados',
    'fashion_underwear_beach':                'Moda Praia/Íntima',
    'fashion_childrens_clothes':              'Moda Infantil',
    'luggage_accessories':                    'Malas e Acessórios',
    'pet_shop':                               'Pet Shop',
    'perfumery':                              'Perfumaria',
    'diapers_and_hygiene':                    'Fraldas e Higiene',
    'industry_commerce_and_business':         'Indústria e Comércio',
    'market_place':                           'Marketplace',
    'signaling_and_security':                 'Sinalização e Segurança',
    'arts_and_craftmanship':                  'Artesanato',
    'art':                                    'Arte',
    'cds_dvds_musicals':                      'CDs e DVDs',
    'dvds_blu_ray':                           'DVDs e Blu-ray',
    'christmas_supplies':                     'Natal',
    'party_supplies':                         'Festas',
    'flowers':                                'Flores',
    'la_cuisine':                             'Culinária',
    'tablets_printing_image':                 'Tablets e Impressão',
    'consoles_games':                         'Games e Consoles',
    'audio':                                  'Áudio',
    'portateis_casa_forno_e_cafe':            'Forno e Café Portátil',
    'portateis_cozinha_e_preparadores':       'Prep. de Cozinha',
}

ticket_categoria = (
    df_itens.groupby('product_category_name_english')['price']
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

ticket_categoria.index = [
    traducao_categorias.get(i, i.replace('_', ' ').title())
    for i in ticket_categoria.index
]

plt.figure(figsize=(10, 6))
ticket_categoria.plot(kind='bar', color='#1D9E75')
plt.title('Ticket médio por categoria (top 15)')
plt.xlabel('Categoria')
plt.ylabel('Preço médio (R$)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '02_ticket_por_categoria.png', dpi=120)
plt.close()
print('  Gráfico 2 salvo: ticket médio por categoria')


# 3. Scatter: atraso vs avaliação
logging.info('Gerando gráfico 3: atraso vs avaliação')

conn = sqlite3.connect(DB_PATH)
df_reviews = pd.read_sql('SELECT order_id, review_score FROM avaliacoes', conn)
conn.close()

df_merged = df_entregues.merge(df_reviews, on='order_id', how='inner')

# Agrupa por faixa de atraso para visualizar a tendência
df_merged['faixa_atraso'] = pd.cut(
    df_merged['dias_atraso'],
    bins=[-100, -3, 0, 3, 7, 100],
    labels=['Muito adiantado', 'Adiantado', 'No prazo', 'Pouco atraso', 'Muito atraso']
)

media_review = df_merged.groupby('faixa_atraso')['review_score'].mean()

plt.figure(figsize=(8, 5))
media_review.plot(kind='bar', color='#534AB7')
plt.title('Avaliação média por faixa de atraso na entrega')
plt.xlabel('Faixa de atraso')
plt.ylabel('Nota média (1-5)')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '03_atraso_vs_avaliacao.png', dpi=120)
plt.close()
print('  Gráfico 3 salvo: atraso vs avaliação')
print(media_review)


# 4. Heatmap de correlação
logging.info('Gerando gráfico 4: heatmap de correlação')

colunas_numericas = [
    'payment_value', 'payment_installments', 'dias_para_entrega',
    'dias_atraso', 'atrasou', 'pagamento_normalizado', 'pagamento_log'
]

nomes_legíveis = {
    'payment_value':         'Valor pago (R$)',
    'payment_installments':  'Nº de parcelas',
    'dias_para_entrega':     'Dias p/ entrega',
    'dias_atraso':           'Dias de atraso',
    'atrasou':               'Atrasou (0/1)',
    'pagamento_normalizado': 'Valor pago (norm.)',
    'pagamento_log':         'Valor pago (log)',
}

correlacao = df_entregues[colunas_numericas].corr()

# Renomeia linhas e colunas antes de plotar
correlacao = correlacao.rename(index=nomes_legíveis, columns=nomes_legíveis)

plt.figure(figsize=(9, 7))
sns.heatmap(correlacao, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlação entre variáveis numéricas')
plt.xticks(rotation=30, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '04_heatmap_correlacao.png', dpi=120)
plt.close()
print('  Gráfico 4 salvo: heatmap de correlação')


# 5. Plotly: evolução mensal de pedidos por categoria
logging.info('Gerando gráfico 5: evolução mensal (Plotly)')

conn = sqlite3.connect(DB_PATH)
df_temporal = pd.read_sql('''
    SELECT
        oi.order_id,
        oi.price,
        p.order_purchase_timestamp,
        t.product_category_name_english AS categoria
    FROM pedidos_limpos p
    JOIN itens_pedido oi ON p.order_id = oi.order_id
    LEFT JOIN produtos pr ON oi.product_id = pr.product_id
    LEFT JOIN categorias_traducao t ON pr.product_category_name = t.product_category_name
''', conn)
conn.close()

df_temporal['order_purchase_timestamp'] = pd.to_datetime(df_temporal['order_purchase_timestamp'])
df_temporal['mes'] = df_temporal['order_purchase_timestamp'].dt.to_period('M').astype(str)

top5_categorias = df_temporal['categoria'].value_counts().head(5).index
df_top5 = df_temporal[df_temporal['categoria'].isin(top5_categorias)]

vendas_mensais = (
    df_top5.groupby(['mes', 'categoria'])['price']
    .sum()
    .reset_index()
)

fig = px.line(
    vendas_mensais,
    x='mes',
    y='price',
    color='categoria',
    title='Evolução mensal de vendas — top 5 categorias',
    labels={'price': 'Receita (R$)', 'mes': 'Mês'}
)
fig.write_html(OUTPUT_DIR / '05_evolucao_mensal.html')
print('  Gráfico 5 salvo: evolução mensal (interativo)')

logging.info('Etapa 3 concluída com sucesso')
print(f'\nTodos os gráficos salvos em: {OUTPUT_DIR}')