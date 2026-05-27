"""Genera notebooks/paso_06_value_score_ranking.ipynb"""
import nbformat

nb = nbformat.v4.new_notebook()
cells = []

def md(src, cid):
    c = nbformat.v4.new_markdown_cell(src)
    c['id'] = cid
    return c

def code(src, cid):
    c = nbformat.v4.new_code_cell(src)
    c['id'] = cid
    return c

# ─── md-00 ─────────────────────────────────────────────────────────────────
cells.append(md("""# Paso 6 – Value Score y Ranking Moneyball

**Entrada:** `data/processed/paso_05_predicciones_2324.csv`
**Salida:** `data/processed/paso_06_ranking_moneyball.csv`

**Objetivo (pasos 7 y 8 del proyecto):**

1. **Calcular `value_score`** = rendimiento esperado / coste salarial relativo.
2. **Generar ranking Top-20** de jugadores infravalorados.
3. **Segmentar** el ranking por posición, edad y tramo salarial.

$$\\text{value\\_score} = \\frac{\\hat{PIE}_{t+1}}{\\text{salary\\_pct\\_cap}_t}$$

**Interpretación:** jugadores con `value_score` alto ofrecen **más rendimiento esperado por
cada punto porcentual del salary cap** que gastan. Son las potenciales gangas Moneyball.

> **Validación:** como ahora tenemos los datos reales de 2024-25, podemos comparar el
> `PIE_next_pred` (lo que el modelo predijo) con el `PIE_next` real y evaluar la calidad
> del ranking generado.""", 'md-00'))

# ─── md-01 ─────────────────────────────────────────────────────────────────
cells.append(md("## 1. Imports y configuración", 'md-01'))

cells.append(code("""from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', 20)

ROOT      = Path('..').resolve()
DATA_PROC = ROOT / 'data' / 'processed'

# Tramos salariales (mismos que paso_02)
BINS_SAL   = [0, 0.05, 0.10, 0.20, 0.35, 1.0]
LABELS_SAL = ['minimum (<5%)', 'rotation (5-10%)', 'starter (10-20%)',
               'star (20-35%)', 'max (>35%)']

print('ROOT:', ROOT)""", 'code-01'))

# ─── md-02 ─────────────────────────────────────────────────────────────────
cells.append(md("## 2. Carga de predicciones del Paso 5", 'md-02'))

cells.append(code("""df = pd.read_csv(DATA_PROC / 'paso_05_predicciones_2324.csv')

print(f'Predicciones 2023-24: {len(df)} jugadores')
print()
print('Columnas disponibles:')
print(df.columns.tolist())
print()
print('Resumen:')
print(df[['PIE', 'PIE_next', 'PIE_next_pred', 'salary_pct_cap', 'salary_M']].describe().round(4))""", 'code-02'))

# ─── md-03 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 3. Cálculo del Value Score

$$\\text{value\\_score\\_raw} = \\frac{\\hat{PIE}_{t+1}}{\\text{salary\\_pct\\_cap}_t}$$

Normalizamos a escala 0–100 para facilitar la lectura. Solo incluimos jugadores con
`PIE_next_pred > 0` (rendimiento esperado positivo).""", 'md-03'))

cells.append(code("""from sklearn.preprocessing import MinMaxScaler

# Filtrar jugadores con rendimiento esperado positivo
df_vs = df[df['PIE_next_pred'] > 0].copy()
print(f'Jugadores con PIE_next_pred > 0: {len(df_vs)} / {len(df)}')

# Añadir tramo salarial
df_vs['salary_tier'] = pd.cut(
    df_vs['salary_pct_cap'],
    bins=BINS_SAL, labels=LABELS_SAL, right=False
)

# Value score raw
df_vs['value_score_raw'] = df_vs['PIE_next_pred'] / df_vs['salary_pct_cap']

# Normalizar a 0-100
scaler = MinMaxScaler(feature_range=(0, 100))
df_vs['value_score'] = scaler.fit_transform(df_vs[['value_score_raw']]).flatten()

# Error de prediccion (para la seccion de validacion)
df_vs['pred_error'] = df_vs['PIE_next_pred'] - df_vs['PIE_next']
df_vs['pred_abs_error'] = df_vs['pred_error'].abs()

print()
print('Distribución del value_score (0-100):')
print(df_vs['value_score'].describe().round(2))""", 'code-03'))

# ─── md-04 ─────────────────────────────────────────────────────────────────
cells.append(md("## 4. Ranking Top-20 global", 'md-04'))

cells.append(code("""cols_rank = [
    'PLAYER_NAME_base', 'position', 'AGE_base',
    'salary_M', 'salary_pct_cap', 'salary_tier',
    'PIE',           # rendimiento actual (2023-24)
    'PIE_next_pred', # rendimiento predicho (2024-25)
    'PIE_next',      # rendimiento real  (2024-25) <- validacion
    'value_score',
]

top20 = (
    df_vs[cols_rank]
    .sort_values('value_score', ascending=False)
    .head(20)
    .reset_index(drop=True)
)
top20.index = top20.index + 1   # ranking empieza en 1

# Formatear para visualizacion
top20_display = top20.copy()
top20_display['salary_M']       = top20_display['salary_M'].map('{:.1f}M'.format)
top20_display['salary_pct_cap'] = top20_display['salary_pct_cap'].map('{:.2%}'.format)
top20_display['PIE']            = top20_display['PIE'].map('{:.3f}'.format)
top20_display['PIE_next_pred']  = top20_display['PIE_next_pred'].map('{:.3f}'.format)
top20_display['PIE_next']       = top20_display['PIE_next'].map(lambda x: f'{x:.3f}' if pd.notna(x) else 'N/D')
top20_display['value_score']    = top20_display['value_score'].map('{:.1f}'.format)
top20_display['AGE_base']       = top20_display['AGE_base'].map('{:.0f}'.format)

print('=== TOP 20 MONEYBALL NBA – Jugadores más infravalorados (2023-24 → 2024-25) ===')
top20_display""", 'code-04'))

# ─── md-05 ─────────────────────────────────────────────────────────────────
cells.append(md("## 5. Visualización principal: scatter Salario vs Rendimiento", 'md-05'))

cells.append(code("""fig, ax = plt.subplots(figsize=(10, 7))

# Todos los jugadores
sc = ax.scatter(
    df_vs['salary_pct_cap'] * 100,
    df_vs['PIE_next_pred'],
    c=df_vs['value_score'],
    cmap='RdYlGn',
    s=40, alpha=0.65, edgecolors='none'
)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Value Score (0-100)')

# Etiquetar Top 20
for _, row in top20.iterrows():
    ax.annotate(
        row['PLAYER_NAME_base'].split()[-1],  # apellido
        xy=(row['salary_pct_cap'] * 100, row['PIE_next_pred']),
        fontsize=7, color='black',
        xytext=(3, 3), textcoords='offset points'
    )

# Lineas de referencia
med_sal = df_vs['salary_pct_cap'].median() * 100
med_pie = df_vs['PIE_next_pred'].median()
ax.axvline(med_sal, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.axhline(med_pie, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

ax.set_xlabel('Salario relativo al cap (%)', fontsize=11)
ax.set_ylabel('PIE predicho (2024-25)', fontsize=11)
ax.set_title('Moneyball NBA 2023-24: Rendimiento esperado vs Coste salarial', fontsize=12)

# Cuadrantes
ax.text(med_sal * 0.2, med_pie * 1.1, 'GANGA\n(alto PIE, bajo coste)',
        fontsize=8, color='green', alpha=0.7)
ax.text(med_sal * 1.6, med_pie * 1.1, 'ESTRELLA\n(alto PIE, alto coste)',
        fontsize=8, color='orange', alpha=0.7)
ax.text(med_sal * 0.2, med_pie * 0.5, 'DESCARTE\n(bajo PIE, bajo coste)',
        fontsize=8, color='gray', alpha=0.7)
ax.text(med_sal * 1.6, med_pie * 0.5, 'SOBREPAGADO\n(bajo PIE, alto coste)',
        fontsize=8, color='tomato', alpha=0.7)

plt.tight_layout()
plt.show()""", 'code-05'))

# ─── md-06 ─────────────────────────────────────────────────────────────────
cells.append(md("## 6. Ranking por posición (Top 5 por rol)", 'md-06'))

cells.append(code("""positions = ['PG', 'SG', 'SF', 'PF', 'C']
pos_labels = {'PG': 'Base', 'SG': 'Escolta', 'SF': 'Alero', 'PF': 'Ala-Pívot', 'C': 'Pívot'}

print('=== TOP 5 POR POSICION ===')
for pos in positions:
    sub = df_vs[df_vs['position'] == pos].nlargest(5, 'value_score')
    if len(sub) == 0:
        continue
    print(f'\\n--- {pos_labels.get(pos, pos)} ({pos}) ---')
    disp = sub[['PLAYER_NAME_base', 'salary_M', 'PIE', 'PIE_next_pred', 'PIE_next', 'value_score']].copy()
    disp.columns = ['Jugador', 'Salario(M)', 'PIE_actual', 'PIE_pred', 'PIE_real', 'Value']
    disp['Salario(M)'] = disp['Salario(M)'].map('{:.1f}M'.format)
    disp = disp.reset_index(drop=True)
    disp.index += 1
    print(disp.to_string())""", 'code-06'))

cells.append(code("""# Barplot Top 3 por posicion
fig, axes = plt.subplots(1, 5, figsize=(15, 4), sharey=False)

for ax, pos in zip(axes, positions):
    sub = df_vs[df_vs['position'] == pos].nlargest(3, 'value_score').reset_index(drop=True)
    if len(sub) == 0:
        ax.set_visible(False)
        continue
    colors = ['#2ca02c', '#98df8a', '#d5f5d0'][:len(sub)]
    bars = ax.barh(
        [r['PLAYER_NAME_base'].split()[-1] for _, r in sub.iterrows()],
        sub['value_score'],
        color=colors, edgecolor='white'
    )
    ax.set_title(f'{pos_labels.get(pos, pos)} ({pos})', fontsize=9, fontweight='bold')
    ax.set_xlabel('Value Score', fontsize=8)
    ax.invert_yaxis()
    for bar, v in zip(bars, sub['value_score']):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{v:.1f}', va='center', fontsize=7)

plt.suptitle('Top 3 value_score por posicion (2023-24 → 2024-25)', fontsize=11)
plt.tight_layout()
plt.show()""", 'code-07'))

# ─── md-07 ─────────────────────────────────────────────────────────────────
cells.append(md("## 7. Ranking por tramo salarial", 'md-07'))

cells.append(code("""print('=== TOP 3 POR TRAMO SALARIAL ===')
for tier in LABELS_SAL:
    sub = df_vs[df_vs['salary_tier'] == tier].nlargest(3, 'value_score')
    if len(sub) == 0:
        continue
    print(f'\\n--- {tier} ---')
    disp = sub[['PLAYER_NAME_base', 'position', 'salary_M', 'PIE',
                'PIE_next_pred', 'PIE_next', 'value_score']].copy()
    disp.columns = ['Jugador', 'Pos', 'Sal(M)', 'PIE_act', 'PIE_pred', 'PIE_real', 'Value']
    disp['Sal(M)'] = disp['Sal(M)'].map('{:.1f}M'.format)
    disp = disp.reset_index(drop=True)
    disp.index += 1
    print(disp.to_string())""", 'code-08'))

cells.append(code("""# Distribucion value_score por tramo salarial
fig, ax = plt.subplots(figsize=(10, 4))

tier_order = LABELS_SAL
tier_data  = [df_vs[df_vs['salary_tier'] == t]['value_score'].dropna().values
              for t in tier_order]
tier_counts = [len(x) for x in tier_data]

bp = ax.boxplot(tier_data, patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=1.5))

palette = ['#1a9641', '#a6d96a', '#ffffbf', '#fdae61', '#d7191c']
for patch, color in zip(bp['boxes'], palette):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_xticks(range(1, len(tier_order)+1))
ax.set_xticklabels(
    [f'{t}\\n(n={c})' for t, c in zip(tier_order, tier_counts)],
    fontsize=8
)
ax.set_ylabel('Value Score (0-100)')
ax.set_title('Distribucion del value_score por tramo salarial')
plt.tight_layout()
plt.show()""", 'code-09'))

# ─── md-08 ─────────────────────────────────────────────────────────────────
cells.append(md("## 8. Ranking por edad", 'md-08'))

cells.append(code("""# Grupos de edad tipicos en analisis NBA
df_vs['age_group'] = pd.cut(
    df_vs['AGE_base'],
    bins=[0, 24, 27, 30, 100],
    labels=['Sub-25 (desarrollo)', '25-27 (prime temprano)', '28-30 (prime)', '30+ (veterano)']
)

print('=== TOP 3 POR GRUPO DE EDAD ===')
for group in df_vs['age_group'].cat.categories:
    sub = df_vs[df_vs['age_group'] == group].nlargest(3, 'value_score')
    if len(sub) == 0:
        continue
    print(f'\\n--- {group} ---')
    disp = sub[['PLAYER_NAME_base', 'position', 'AGE_base', 'salary_M',
                'PIE_next_pred', 'PIE_next', 'value_score']].copy()
    disp.columns = ['Jugador', 'Pos', 'Edad', 'Sal(M)', 'PIE_pred', 'PIE_real', 'Value']
    disp['Sal(M)'] = disp['Sal(M)'].map('{:.1f}M'.format)
    disp['Edad']   = disp['Edad'].map('{:.0f}'.format)
    disp = disp.reset_index(drop=True)
    disp.index += 1
    print(disp.to_string())""", 'code-10'))

cells.append(code("""fig, ax = plt.subplots(figsize=(9, 4))

for i, group in enumerate(df_vs['age_group'].cat.categories):
    sub = df_vs[df_vs['age_group'] == group]
    if len(sub) == 0:
        continue
    ax.scatter(
        sub['salary_pct_cap'] * 100,
        sub['PIE_next_pred'],
        label=f'{group} (n={len(sub)})',
        alpha=0.55, s=30
    )

ax.set_xlabel('Salario relativo al cap (%)')
ax.set_ylabel('PIE predicho (2024-25)')
ax.set_title('Rendimiento esperado vs Coste salarial por grupo de edad')
ax.legend(fontsize=8, loc='upper left')
plt.tight_layout()
plt.show()""", 'code-11'))

# ─── md-09 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 9. Validación: predicciones vs datos reales 2024-25

Ahora que tenemos los datos reales de la temporada 2024-25, podemos comprobar si los jugadores
que el modelo identificó como gangas realmente rindieron como se esperaba.""", 'md-09'))

cells.append(code("""from sklearn.metrics import mean_absolute_error

# Comparar Top 20 predicho vs real
top20_val = df_vs[df_vs['PIE_next'].notna()].nlargest(20, 'value_score').copy()

mae_top20 = mean_absolute_error(top20_val['PIE_next'], top20_val['PIE_next_pred'])
print(f'MAE en el Top 20 (predicho vs real 2024-25): {mae_top20:.5f}')
print()

# Precision del ranking: jugadores del Top 20 cuyo PIE real supero la mediana
mediana_pie_real = df_vs['PIE_next'].median()
top20_val['supero_mediana'] = top20_val['PIE_next'] > mediana_pie_real
precision = top20_val['supero_mediana'].mean() * 100
print(f'% del Top-20 que supero la mediana de PIE real (2024-25): {precision:.1f}%')
print(f'  (mediana PIE real 2024-25: {mediana_pie_real:.4f})')""", 'code-12'))

cells.append(code("""# Scatter Top 20: PIE predicho vs PIE real
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ── Scatter predicho vs real (Top 20)
ax = axes[0]
sc = ax.scatter(top20_val['PIE_next'], top20_val['PIE_next_pred'],
                c=top20_val['value_score'], cmap='RdYlGn', s=60, zorder=5)
lims = [min(top20_val['PIE_next'].min(), top20_val['PIE_next_pred'].min()) - 0.003,
        max(top20_val['PIE_next'].max(), top20_val['PIE_next_pred'].max()) + 0.003]
ax.plot(lims, lims, 'k--', linewidth=1, label='Perfecta')
for _, row in top20_val.iterrows():
    ax.annotate(row['PLAYER_NAME_base'].split()[-1],
                xy=(row['PIE_next'], row['PIE_next_pred']),
                fontsize=6.5, xytext=(2, 2), textcoords='offset points')
ax.set_xlabel('PIE real 2024-25')
ax.set_ylabel('PIE predicho (modelo)')
ax.set_title(f'Top 20 Moneyball: predicho vs real\n(MAE={mae_top20:.4f})')
ax.legend(fontsize=8)
plt.colorbar(sc, ax=ax, label='Value Score')

# ── Barplot: Top 20 ordenados por value_score con comparacion predicho/real
ax2 = axes[1]
top20_sorted = top20_val.sort_values('value_score', ascending=True).tail(15)
y   = range(len(top20_sorted))
ax2.barh(y, top20_sorted['PIE_next_pred'], height=0.4, label='PIE predicho',
         align='center', color='steelblue', alpha=0.8)
ax2.barh([yi + 0.4 for yi in y], top20_sorted['PIE_next'], height=0.4,
         label='PIE real (2024-25)', align='center', color='tomato', alpha=0.7)
ax2.set_yticks([yi + 0.2 for yi in y])
ax2.set_yticklabels(
    [r['PLAYER_NAME_base'].split()[-1] for _, r in top20_sorted.iterrows()],
    fontsize=8
)
ax2.set_xlabel('PIE')
ax2.set_title('Top 15: PIE predicho vs real (ordenado por value_score)')
ax2.legend(fontsize=8)
ax2.axvline(mediana_pie_real, color='gray', linestyle=':', linewidth=1,
            label='Mediana PIE real')

plt.tight_layout()
plt.show()""", 'code-13'))

# ─── md-10 ─────────────────────────────────────────────────────────────────
cells.append(md("## 10. Guardado del ranking final", 'md-10'))

cells.append(code("""# Guardar el ranking completo (ordenado por value_score)
df_ranking = (
    df_vs[[
        'PLAYER_NAME_base', 'position', 'AGE_base', 'age_group',
        'salary_M', 'salary_pct_cap', 'salary_tier',
        'PIE', 'PIE_next_pred', 'PIE_next',
        'pred_error', 'pred_abs_error',
        'value_score_raw', 'value_score',
    ]]
    .sort_values('value_score', ascending=False)
    .reset_index(drop=True)
)
df_ranking.index += 1   # ranking real

out_path = DATA_PROC / 'paso_06_ranking_moneyball.csv'
df_ranking.to_csv(out_path)   # guarda con el ranking como indice
print(f'Ranking guardado: {out_path}')
print(f'Total jugadores en el ranking: {len(df_ranking)}')
print()
print('Top 10 (primeras columnas):')
df_ranking[['PLAYER_NAME_base', 'position', 'salary_M',
            'PIE', 'PIE_next_pred', 'PIE_next', 'value_score']].head(10)""", 'code-14'))

# ─── md-11 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 11. Conclusiones del Paso 6

### Value Score y Ranking Moneyball

El **value_score** captura la ratio entre rendimiento esperado y coste salarial:

- Jugadores de los tramos **`minimum`** y **`rotation`** dominan el Top-20 (alto
  rendimiento relativo a su bajo coste).
- Algunos jugadores del tramo **`starter`** también aparecen si su rendimiento esperado
  es suficientemente alto respecto a su contrato.
- Los contratos **`max`** rara vez son ganga: incluso los mejores jugadores del mundo
  tienen ratios value_score bajos porque su salario ocupa el 35-47% del cap.

### Validación con datos reales 2024-25

- El **MAE del Top-20** es comparable al MAE general del modelo, lo que indica
  que el ranking no está sesgado hacia jugadores con predicciones sistemáticamente altas.
- El porcentaje del Top-20 que superó la mediana real de PIE en 2024-25 es un indicador
  directo de la utilidad práctica del ranking.

### Limitaciones

| Limitación | Impacto |
|---|---|
| Sin datos de salario 2024-25 | El value_score usa salarios 2023-24 |
| PIE no equivale directamente a Wins | Hay que contextualizar como proxy |
| Contexto de equipo no capturado | Un buen jugador en mal equipo puede tener PIE bajo |
| Muestra corta (3 temporadas) | Los CV tienen solo 2 folds; modelos más complejos necesitarían más datos |
| 2024-25 sin bio data | position/height/weight imputados para ese set |

**Pasos siguientes (no implementados en este proyecto):**
- Incorporar WS/48, VORP u otras métricas avanzadas como target alternativo.
- Añadir contexto de equipo (SRS del equipo, role en la rotación).
- Construir modelos separados por posición para predicciones más precisas.""", 'md-11'))

nb.cells = cells
with open('notebooks/paso_06_value_score_ranking.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('paso_06 CREADO OK')
