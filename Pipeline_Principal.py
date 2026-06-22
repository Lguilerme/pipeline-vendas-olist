import subprocess
import sys
import logging

logging.basicConfig(
    filename='coleta.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

etapas = [
    'coleta.py',
    'limpeza.py',
    'eda.py',
    'modelos.py',
    'avaliacao.py',
    'relatorio.py',
]

print('=== Pipeline de análise — E-commerce Olist ===\n')

for etapa in etapas:
    print(f'\n{"="*60}')
    print(f'Executando: {etapa}')
    print("="*60)
    logging.info(f'Iniciando {etapa}')

    resultado = subprocess.run([sys.executable, etapa])

    if resultado.returncode != 0:
        logging.error(f'{etapa} falhou com código {resultado.returncode}')
        print(f'\nErro em {etapa}. Pipeline interrompido.')
        sys.exit(1)

    logging.info(f'{etapa} concluída')

print('\n\nPipeline completo executado com sucesso!')