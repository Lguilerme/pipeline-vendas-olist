# Pipeline de Análise de Vendas — E-commerce Olist 🇧🇷

Pipeline completo de dados em Python aplicado ao [dataset público da Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (~100 mil pedidos de e-commerce brasileiro, 2016-2018), cobrindo coleta, limpeza, análise exploratória, modelagem de machine learning, avaliação e geração de relatório.

Projeto desenvolvido como consolidação prática de um bootcamp de Análise de Dados e Automação com Python.

---

## Pergunta de negócio

> **Quais fatores mais influenciam o atraso na entrega de um pedido, e é possível prever se um pedido vai atrasar antes de ele ser despachado?**

Como pergunta secundária, o projeto também investiga: **o atraso na entrega afeta a avaliação que o cliente dá ao pedido?**

---

## Estrutura do projeto

```
olist-pipeline/
│
├── data/                          # CSVs originais do Kaggle (não versionados)
├── db/
│   └── olist.db                   # banco SQLite gerado pelo pipeline
├── output/
│   ├── graficos/                  # gráficos da análise exploratória
│   ├── modelos/                   # modelos treinados (.pkl) + importância de features
│   ├── avaliacao/                 # matriz de confusão, curva ROC, etc.
│   └── relatorio_final.csv        # resumo executivo com as principais métricas
│
├── 1 - coleta.py                   # carrega CSVs + dados da API do IBGE no SQLite
├── 2 - limpeza.py                  # tratamento de nulos, tipos e features derivadas
├── 3 - eda.py                      # análise exploratória (matplotlib, seaborn, plotly)
├── 4 - modelos.py                  # classificação de atraso + regressão de pagamento
├── 5 - avaliacao.py                # métricas e gráficos de avaliação dos modelos
├── 6 - relatorio.py                # consolida tudo em relatorio_final.csv
├── pipeline_principal.py          # executa as 6 etapas em sequência
│
├── requirements.txt
└── coleta.log                     # log gerado automaticamente durante a execução
```

---

## Como executar

### 1. Clonar o repositório

```bash
git clone https://github.com/Lguilerme/pipeline-vendas-olist.git
cd pipeline-vendas-olist
```

### 2. Criar ambiente virtual e instalar dependências

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac

pip install -r requirements.txt
```

### 3. Baixar o dataset

Baixe o [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) no Kaggle e extraia os 9 arquivos CSV dentro da pasta `data/`.

### 4. Rodar o pipeline completo

```bash
python Pipeline_Principal.py
```

Ou executar cada etapa individualmente:

```bash
python coleta.py
python limpeza.py
python eda.py
python modelos.py
python avaliacao.py
python relatorio.py
```

---

## Principais resultados
 
| Métrica | Valor |
|---|---|
| Pedidos analisados | 103.887 |
| Pedidos efetivamente entregues | 100.755 |
| Taxa geral de atraso | 6,74% |
| Ticket médio | R$ 153,06 |
| Estado com mais pedidos | SP |
| AUC — modelo de previsão de atraso (RandomForest) | 0,6117 |
| R² — modelo de previsão do valor de pagamento | 0,1072 |
| MAE — modelo de previsão do valor de pagamento | R$ 97,63 |

> Os valores acima são gerados automaticamente em `output/relatorio_final.csv` a cada execução do pipeline.

### Insights extraídos
 
- **Atraso e satisfação**: pedidos entregues com muito atraso recebem nota média **1,68**, enquanto pedidos muito adiantados recebem **4,30**. Uma queda de quase 60% na satisfação do cliente.
- **AUC 0,61 é um resultado honesto**: as features disponíveis *antes* da entrega (valor, parcelas, estado, forma de pagamento) têm poder preditivo limitado sobre o atraso. A conclusão de negócio é que o atraso depende mais de fatores logísticos como distância e transportadora, que não estão disponíveis na base no momento do pedido.
- **R² 0,1072 na regressão**: o modelo explica 10,7% da variação no valor de pagamento esperado, pois o preço depende principalmente do produto específico. Próximo passo natural: incluir categoria e peso do produto como features.

### Destaques visuais

- **Boxplot de atraso por estado** — identifica quais regiões do Brasil têm maior tempo de entrega além do prometido
- **Avaliação média por faixa de atraso** — mostra o impacto direto do atraso na satisfação do cliente
- **Curva ROC e matriz de confusão** — avaliam a capacidade do modelo de prever atrasos antes da entrega
- **Gráfico interativo (Plotly)** — evolução mensal de vendas por categoria, disponível em `output/graficos/05_evolucao_mensal.html`

---

## Decisões técnicas

- **Sem vazamento de dados (data leakage)**: o modelo de previsão de atraso usa apenas informações disponíveis *antes* da entrega (valor pago, forma de pagamento, estado do cliente), nunca a data real de entrega.
- **Balanceamento com SMOTE**: a classe "atrasou" é minoritária na base, então o conjunto de treino é balanceado antes do treinamento.
- **Comparação de modelos**: RandomForest e XGBoost são treinados e comparados pelo AUC; o melhor é salvo automaticamente.
- **Logging estruturado**: todas as etapas registram progresso e erros em `coleta.log`, facilitando depuração e auditoria do pipeline.

---

## Tecnologias

Python · Pandas · NumPy · SQLite · scikit-learn · XGBoost · imbalanced-learn · Matplotlib · Seaborn · Plotly · Requests (API IBGE)

---

## Autor

**Luis Guilherme**
[LinkedIn](https://linkedin.com/in/luis-gui/) · [GitHub](https://github.com/Lguilerme)
