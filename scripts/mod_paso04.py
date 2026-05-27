import nbformat

with open('notebooks/paso_04_con_target.ipynb', 'r', encoding='utf-8') as f:
    nb4 = nbformat.read(f, as_version=4)

for cell in nb4.cells:
    cid = cell.get('id', '')

    if cid == 'md-00':
        cell['source'] = (
            "# Paso 4 – Creación del target futuro por desplazamiento temporal\n\n"
            "**Entrada:** `data/processed/paso_03_filtrado.csv`  \n"
            "**Salida:** `data/processed/paso_04_con_target.csv`\n\n"
            "**Objetivo:** construir la **variable dependiente** del modelo: el rendimiento del mismo "
            "jugador en la temporada siguiente.\n\n"
            "Dado un jugador en la temporada $t$, predecimos su rendimiento en $t+1$:\n\n"
            "$$\\text{PIE\\_next}_{i,t} = \\text{PIE}_{i,\\,t+1}$$\n\n"
            "**Targets creados:**\n\n"
            "| Variable | Descripción |\n"
            "|---|---|\n"
            "| `PIE_next` | PIE del jugador en temporada t+1 *(target principal)* |\n"
            "| `NET_RATING_next` | NET_RATING en t+1 |\n"
            "| `PTS_next` | Puntos totales en t+1 |\n"
            "| `TS_PCT_next` | True Shooting % en t+1 |\n\n"
            "**Splits del dataset final:**\n\n"
            "| Split | Temporadas | Uso |\n"
            "|---|---|---|\n"
            "| `train` | **2021-22, 2022-23, 2023-24** | Entrenar y validar con CV temporal |\n"
            "| `predict` | **2024-25** | Evaluación: datos reales disponibles para comparar predicciones |\n\n"
            "> **Nota clave:** los registros de 2023-24 tienen como target el PIE **real** de 2024-25 "
            "(disponible en `consolidated_players.csv`). La última fold del CV es por tanto una "
            "evaluación con ground truth real."
        )

    elif cid == 'code-01':
        cell['source'] = (
            "from pathlib import Path\n\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "pd.set_option('display.max_columns', 40)\n"
            "pd.set_option('display.float_format', '{:.3f}'.format)\n\n"
            "ROOT      = Path('..').resolve()\n"
            "DATA_PROC = ROOT / 'data' / 'processed'\n\n"
            "# 2020-21 eliminada en Paso 3. Ventana: 2021-22 (train) -> 2024-25 (evaluacion)\n"
            "SEASON_NEXT = {\n"
            "    '2021-22': '2022-23',\n"
            "    '2022-23': '2023-24',\n"
            "    '2023-24': '2024-25',\n"
            "}\n"
            "SEASON_ORDER = {'2021-22': 1, '2022-23': 2, '2023-24': 3, '2024-25': 4}"
        )

    elif cid == 'code-08':
        cell['source'] = (
            "cobertura = df[df['SEASON'] != '2024-25'].groupby('SEASON').apply(\n"
            "    lambda g: pd.Series({\n"
            "        'total_train'    : len(g),\n"
            "        'con_target'     : g['PIE_next'].notna().sum(),\n"
            "        'sin_target'     : g['PIE_next'].isna().sum(),\n"
            "        'pct_con_target' : round(g['PIE_next'].notna().mean() * 100, 1),\n"
            "    })\n"
            ", include_groups=False)\n\n"
            "print('Cobertura del target por temporada (2021-22 a 2023-24):')\n"
            "print('  -> target de 2023-24 = PIE real de 2024-25 (ground truth disponible)')\n"
            "cobertura"
        )

    elif cid == 'md-07':
        cell['source'] = (
            "## 7. Etiqueta de split: train / predict\n\n"
            "- **`train`**: temporadas 2021-22, 2022-23, 2023-24. Cada fila tiene `PIE_next` conocido.\n"
            "  - El target de 2023-24 es el PIE **real** de 2024-25 ya disponible.\n"
            "- **`predict`**: temporada 2024-25. Se aplica el modelo entrenado y se comparan\n"
            "  las predicciones con los datos reales de esa temporada.\n\n"
            "> **Diferencia con el diseño anterior:** 2024-25 era el futuro puro (sin datos reales).\n"
            "> Ahora es un **conjunto de evaluacion con ground truth**: podemos medir la calidad\n"
            "> de las predicciones comparandolas con lo que realmente ocurrio."
        )

    elif cid == 'code-19':
        cell['source'] = (
            "filtros = pd.DataFrame([\n"
            "    {'paso': 'Paso 2 (entrada)',              'registros': 2817,      'eliminados': '---'},\n"
            "    {'paso': 'Paso 3 - MIN_base < 500',       'registros': '~1 838',  'eliminados': '~979'},\n"
            "    {'paso': 'Paso 3 - Sin salario (2021-24)','registros': '~1 650',  'eliminados': '~188'},\n"
            "    {'paso': 'Paso 3 - Temporada 2020-21',    'registros': '~1 334',  'eliminados': '~316'},\n"
            "    {'paso': 'Paso 4 - Sin target futuro',    'registros': len(df),   'eliminados': 1334 - len(df)},\n"
            "])\n"
            "filtros"
        )

    elif cid == 'md-12':
        cell['source'] = (
            "## 12. Conclusiones del Paso 4\n\n"
            "### Resumen de filtros acumulados (Pasos 2-4)\n\n"
            "| Paso | Filtro | Eliminados | Restantes |\n"
            "|---|---|---|---|\n"
            "| Paso 2 | Entrada | --- | 2 817 |\n"
            "| Paso 3 | `MIN_base < 500` | ~979 | ~1 838 |\n"
            "| Paso 3 | Sin salario (2021-24) | ~188 | ~1 650 |\n"
            "| Paso 3 | Temporada 2020-21 | ~316 | ~1 334 |\n"
            "| Paso 4 | Sin target futuro | ~250 | ~1 080 |\n\n"
            "### Splits del dataset de modelado\n\n"
            "| Split | Temporadas | Uso |\n"
            "|---|---|---|\n"
            "| `train` | 2021-22, 2022-23, 2023-24 | Entrenar y validar con CV temporal |\n"
            "| `predict` | 2024-25 | Prediccion + evaluacion contra datos reales |\n\n"
            "### Calidad del target PIE_next\n\n"
            "- Correlacion `PIE` (t) -> `PIE_next` (t+1): **r ~0.85**.\n"
            "- **Baseline MAE** (predecir `PIE_next = PIE`): ~0.013.\n"
            "- Los registros de **2023-24** tienen como target el PIE **real de 2024-25**.\n\n"
            "**Siguiente paso (Paso 5):** entrenar modelos (Baseline, Ridge, Lasso, GBM) "
            "con validacion cruzada temporal."
        )

with open('notebooks/paso_04_con_target.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb4, f)
print('paso_04 OK')
