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
2. **Generar ranking Top-20 global** de jugadores infravalorados.
3. **Segmentar** el ranking por:
   - Posición (PG, SG, SF, PF, C)
   - Rango de edad (19-23 / 24-28 / 29-33 / 34+)
   - Tramo salarial (minimum / rotation / starter / star / max)
   - Combinaciones posición × edad y posición × salario

$$\\text{value\\_score} = \\frac{\\hat{PIE}_{t+1}}{\\text{salary\\_pct\\_cap}_t}$$

> **Validación:** comparamos `PIE_next_pred` con el `PIE_next` real de 2024-25.""", 'md-00'))

# ─── md-01 ─────────────────────────────────────────────────────────────────
cells.append(md("## 1. Imports y configuración", 'md-01'))

cells.append(code("""from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 30)

ROOT      = Path('..').resolve()
DATA_PROC = ROOT / 'data' / 'processed'

# Tramos salariales
BINS_SAL   = [0, 0.05, 0.10, 0.20, 0.35, 1.0]
LABELS_SAL = ['minimum (<5%)', 'rotation (5-10%)', 'starter (10-20%)',
               'star (20-35%)', 'max (>35%)']

# Rangos de edad
BINS_AGE   = [18, 23, 28, 33, 60]
LABELS_AGE = ['19-23 (joven)', '24-28 (prime temprano)', '29-33 (prime)', '34+ (veterano)']

# Posiciones
POSITIONS  = ['PG', 'SG', 'SF', 'PF', 'C']
POS_LABEL  = {'PG': 'Base', 'SG': 'Escolta', 'SF': 'Alero', 'PF': 'Ala-Pivot', 'C': 'Pivot'}

print('ROOT:', ROOT)""", 'code-01'))

# ─── md-02 ─────────────────────────────────────────────────────────────────
cells.append(md("## 2. Carga de predicciones del Paso 5", 'md-02'))

cells.append(code("""df = pd.read_csv(DATA_PROC / 'paso_05_predicciones_2324.csv')

print(f'Predicciones 2023-24: {len(df)} jugadores')
print(df[['PIE', 'PIE_next', 'PIE_next_pred', 'salary_pct_cap', 'salary_M']].describe().round(4))""", 'code-02'))

# ─── md-03 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 3. Cálculo del Value Score y asignación de segmentos

Solo incluimos jugadores con `PIE_next_pred > 0` (rendimiento esperado positivo).""", 'md-03'))

cells.append(code("""# Filtrar jugadores con rendimiento positivo esperado
df_vs = df[df['PIE_next_pred'] > 0].copy()
print(f'Jugadores con PIE_next_pred > 0: {len(df_vs)} / {len(df)}')

# ── Tramo salarial ───────────────────────────────────────────────────────────
df_vs['salary_tier'] = pd.cut(
    df_vs['salary_pct_cap'],
    bins=BINS_SAL, labels=LABELS_SAL, right=False
)

# ── Rango de edad ────────────────────────────────────────────────────────────
df_vs['age_group'] = pd.cut(
    df_vs['AGE_base'],
    bins=BINS_AGE, labels=LABELS_AGE, right=True
)

# ── Value score raw y normalizado 0-100 ─────────────────────────────────────
df_vs['value_score_raw'] = df_vs['PIE_next_pred'] / df_vs['salary_pct_cap']
scaler = MinMaxScaler(feature_range=(0, 100))
df_vs['value_score'] = scaler.fit_transform(df_vs[['value_score_raw']]).flatten()

# ── Error de prediccion ──────────────────────────────────────────────────────
df_vs['pred_error']     = df_vs['PIE_next_pred'] - df_vs['PIE_next']
df_vs['pred_abs_error'] = df_vs['pred_error'].abs()

print()
print('Distribucion por rango de edad:')
print(df_vs['age_group'].value_counts().sort_index())
print()
print('Distribucion por tramo salarial:')
print(df_vs['salary_tier'].value_counts())
print()
print('Distribucion por posicion:')
print(df_vs['position'].value_counts())""", 'code-03'))

# ─── md-04 ─────────────────────────────────────────────────────────────────
cells.append(md("## 4. Ranking Top-20 global", 'md-04'))

cells.append(code("""def fmt_rank(sub, n=20):
    \"\"\"Devuelve DataFrame formateado para mostrar (hasta n filas).\"\"\"
    cols = ['PLAYER_NAME_base', 'position', 'AGE_base',
            'salary_M', 'salary_pct_cap',
            'PIE', 'PIE_next_pred', 'PIE_next', 'value_score']
    out = sub[cols].head(n).reset_index(drop=True).copy()
    out.index += 1
    out['salary_M']       = out['salary_M'].map('{:.1f}M'.format)
    out['salary_pct_cap'] = out['salary_pct_cap'].map('{:.2%}'.format)
    out['PIE']            = out['PIE'].map('{:.3f}'.format)
    out['PIE_next_pred']  = out['PIE_next_pred'].map('{:.3f}'.format)
    out['PIE_next']       = out['PIE_next'].map(lambda x: f'{x:.3f}' if pd.notna(x) else 'N/D')
    out['value_score']    = out['value_score'].map('{:.1f}'.format)
    out['AGE_base']       = out['AGE_base'].map('{:.0f}'.format)
    out.columns = ['Jugador', 'Pos', 'Edad', 'Salario', '%Cap',
                   'PIE_act', 'PIE_pred', 'PIE_real', 'Value']
    return out

top20_global = df_vs.sort_values('value_score', ascending=False)

print('=== TOP 20 MONEYBALL NBA – Jugadores mas infravalorados (2023-24 -> 2024-25) ===')
fmt_rank(top20_global, n=20)""", 'code-04'))

# ─── md-05 ─────────────────────────────────────────────────────────────────
cells.append(md("## 5. Visualización: scatter Salario vs Rendimiento (Top-20 etiquetado)", 'md-05'))

cells.append(code("""top20_ids = set(top20_global.head(20)['PLAYER_NAME_base'])

fig, ax = plt.subplots(figsize=(10, 7))

sc = ax.scatter(
    df_vs['salary_pct_cap'] * 100,
    df_vs['PIE_next_pred'],
    c=df_vs['value_score'],
    cmap='RdYlGn', s=40, alpha=0.65, edgecolors='none'
)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Value Score (0-100)')

for _, row in top20_global.head(20).iterrows():
    ax.annotate(
        row['PLAYER_NAME_base'].split()[-1],
        xy=(row['salary_pct_cap'] * 100, row['PIE_next_pred']),
        fontsize=7, color='black',
        xytext=(3, 3), textcoords='offset points'
    )

med_sal = df_vs['salary_pct_cap'].median() * 100
med_pie = df_vs['PIE_next_pred'].median()
ax.axvline(med_sal, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.axhline(med_pie, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

ax.text(med_sal * 0.2, med_pie * 1.12, 'GANGA\\n(alto PIE, bajo coste)',
        fontsize=8, color='green', alpha=0.8)
ax.text(med_sal * 1.5, med_pie * 1.12, 'ESTRELLA\\n(alto PIE, alto coste)',
        fontsize=8, color='orange', alpha=0.8)
ax.text(med_sal * 0.2, med_pie * 0.45, 'DESCARTE\\n(bajo PIE, bajo coste)',
        fontsize=8, color='gray', alpha=0.7)
ax.text(med_sal * 1.5, med_pie * 0.45, 'SOBREPAGADO\\n(bajo PIE, alto coste)',
        fontsize=8, color='tomato', alpha=0.8)

ax.set_xlabel('Salario relativo al cap (%)', fontsize=11)
ax.set_ylabel('PIE predicho (2024-25)', fontsize=11)
ax.set_title('Moneyball NBA 2023-24: Rendimiento esperado vs Coste salarial', fontsize=12)
plt.tight_layout()
plt.show()""", 'code-05'))

# ─── md-06 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 6. Ranking Top-20 por posición

Un ranking independiente para cada uno de los cinco roles de la NBA.""", 'md-06'))

cells.append(code("""for pos in POSITIONS:
    sub = df_vs[df_vs['position'] == pos].sort_values('value_score', ascending=False)
    n_disp = min(20, len(sub))
    if n_disp == 0:
        print(f'--- {POS_LABEL[pos]} ({pos}): sin datos ---')
        continue
    print(f'=== TOP {n_disp} {POS_LABEL[pos].upper()} ({pos}) ===')
    display(fmt_rank(sub, n=20))
    print()""", 'code-06'))

cells.append(code("""# Barplot Top-5 por posicion (visual comparativo)
fig, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=False)

for ax, pos in zip(axes, POSITIONS):
    sub = df_vs[df_vs['position'] == pos].nlargest(5, 'value_score').reset_index(drop=True)
    if len(sub) == 0:
        ax.set_visible(False)
        continue
    colors = ['#1a9641', '#4dac26', '#a6d96a', '#d9ef8b', '#ffffbf'][:len(sub)]
    bars = ax.barh(
        [r['PLAYER_NAME_base'].split()[-1] for _, r in sub.iterrows()],
        sub['value_score'],
        color=colors, edgecolor='white'
    )
    ax.set_title(f'{POS_LABEL[pos]} ({pos})', fontsize=9, fontweight='bold')
    ax.set_xlabel('Value Score', fontsize=8)
    ax.invert_yaxis()
    for bar, v in zip(bars, sub['value_score']):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f'{v:.1f}', va='center', fontsize=7)

plt.suptitle('Top 5 value_score por posicion', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.show()""", 'code-07'))

# ─── md-07 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 7. Ranking Top-20 por rango de edad

Rangos: **19-23** (joven) / **24-28** (prime temprano) / **29-33** (prime) / **34+** (veterano).""", 'md-07'))

cells.append(code("""for group in LABELS_AGE:
    sub = df_vs[df_vs['age_group'] == group].sort_values('value_score', ascending=False)
    n_disp = min(20, len(sub))
    if n_disp == 0:
        print(f'--- {group}: sin datos ---')
        continue
    print(f'=== TOP {n_disp} | {group.upper()} ===')
    display(fmt_rank(sub, n=20))
    print()""", 'code-08'))

cells.append(code("""# Scatter por grupo de edad
fig, ax = plt.subplots(figsize=(9, 5))

palette = ['#2171b5', '#6baed6', '#fc8d59', '#d73027']
for i, group in enumerate(LABELS_AGE):
    sub = df_vs[df_vs['age_group'] == group]
    if len(sub) == 0:
        continue
    ax.scatter(
        sub['salary_pct_cap'] * 100,
        sub['PIE_next_pred'],
        label=f'{group} (n={len(sub)})',
        alpha=0.6, s=35, color=palette[i]
    )

ax.set_xlabel('Salario relativo al cap (%)')
ax.set_ylabel('PIE predicho (2024-25)')
ax.set_title('Rendimiento esperado vs Coste por grupo de edad')
ax.legend(fontsize=8, loc='upper right')
plt.tight_layout()
plt.show()""", 'code-09'))

# ─── md-08 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 8. Ranking Top-20 por tramo salarial

Segmenta el mercado en cinco niveles de coste relativo al cap.""", 'md-08'))

cells.append(code("""for tier in LABELS_SAL:
    sub = df_vs[df_vs['salary_tier'] == tier].sort_values('value_score', ascending=False)
    n_disp = min(20, len(sub))
    if n_disp == 0:
        print(f'--- {tier}: sin datos ---')
        continue
    print(f'=== TOP {n_disp} | {tier.upper()} ===')
    display(fmt_rank(sub, n=20))
    print()""", 'code-10'))

cells.append(code("""# Boxplot value_score por tramo salarial
fig, ax = plt.subplots(figsize=(10, 4))

tier_data   = [df_vs[df_vs['salary_tier'] == t]['value_score'].dropna().values for t in LABELS_SAL]
tier_counts = [len(x) for x in tier_data]

bp = ax.boxplot(tier_data, patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=1.5))

palette = ['#1a9641', '#a6d96a', '#ffffbf', '#fdae61', '#d7191c']
for patch, color in zip(bp['boxes'], palette):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_xticks(range(1, len(LABELS_SAL) + 1))
ax.set_xticklabels(
    [f'{t}\\n(n={c})' for t, c in zip(LABELS_SAL, tier_counts)],
    fontsize=8
)
ax.set_ylabel('Value Score (0-100)')
ax.set_title('Distribucion del value_score por tramo salarial')
plt.tight_layout()
plt.show()""", 'code-11'))

# ─── md-09 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 9. Ranking cruzado: Posición × Rango de edad

Top-20 (o todos los disponibles) para cada combinación de posición y rango de edad.
Ejemplo: los mejores bases de 19 a 23 años.""", 'md-09'))

cells.append(code("""for pos in POSITIONS:
    for group in LABELS_AGE:
        sub = (
            df_vs[(df_vs['position'] == pos) & (df_vs['age_group'] == group)]
            .sort_values('value_score', ascending=False)
        )
        if len(sub) == 0:
            continue
        n_disp = min(20, len(sub))
        print(f'=== TOP {n_disp} | {POS_LABEL[pos].upper()} ({pos}) | {group.upper()} ===')
        display(fmt_rank(sub, n=20))
        print()""", 'code-12'))

# ─── md-10 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 10. Ranking cruzado: Posición × Tramo salarial

Top-20 para cada combinación de posición y nivel de contrato.
Ejemplo: los mejores pivots de contrato mínimo.""", 'md-10'))

cells.append(code("""for pos in POSITIONS:
    for tier in LABELS_SAL:
        sub = (
            df_vs[(df_vs['position'] == pos) & (df_vs['salary_tier'] == tier)]
            .sort_values('value_score', ascending=False)
        )
        if len(sub) == 0:
            continue
        n_disp = min(20, len(sub))
        print(f'=== TOP {n_disp} | {POS_LABEL[pos].upper()} ({pos}) | {tier.upper()} ===')
        display(fmt_rank(sub, n=20))
        print()""", 'code-13'))

# ─── md-11 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 11. Validación: predicciones vs datos reales 2024-25""", 'md-11'))

cells.append(code("""# MAE y precision del Top-20 global
top20_val = df_vs[df_vs['PIE_next'].notna()].nlargest(20, 'value_score').copy()

mae_top20 = mean_absolute_error(top20_val['PIE_next'], top20_val['PIE_next_pred'])
mediana_pie_real = df_vs['PIE_next'].median()
top20_val['supero_mediana'] = top20_val['PIE_next'] > mediana_pie_real
precision = top20_val['supero_mediana'].mean() * 100

print(f'MAE Top-20 (predicho vs real 2024-25): {mae_top20:.5f}')
print(f'% del Top-20 que supero la mediana PIE real (2024-25): {precision:.1f}%')
print(f'  Mediana PIE real 2024-25: {mediana_pie_real:.4f}')""", 'code-14'))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ── Scatter predicho vs real ────────────────────────────────────────────────
ax = axes[0]
sc = ax.scatter(
    top20_val['PIE_next'], top20_val['PIE_next_pred'],
    c=top20_val['value_score'], cmap='RdYlGn', s=60, zorder=5
)
lims = [
    min(top20_val['PIE_next'].min(), top20_val['PIE_next_pred'].min()) - 0.003,
    max(top20_val['PIE_next'].max(), top20_val['PIE_next_pred'].max()) + 0.003,
]
ax.plot(lims, lims, 'k--', linewidth=1, label='Prediccion perfecta')
for _, row in top20_val.iterrows():
    ax.annotate(
        row['PLAYER_NAME_base'].split()[-1],
        xy=(row['PIE_next'], row['PIE_next_pred']),
        fontsize=6.5, xytext=(2, 2), textcoords='offset points'
    )
ax.set_xlabel('PIE real 2024-25')
ax.set_ylabel('PIE predicho (modelo)')
title_str = f'Top 20 Moneyball: predicho vs real (MAE={mae_top20:.4f})'
ax.set_title(title_str)
ax.legend(fontsize=8)
plt.colorbar(sc, ax=ax, label='Value Score')

# ── Barplot Top-15: predicho vs real ────────────────────────────────────────
ax2 = axes[1]
top15 = top20_val.sort_values('value_score', ascending=True).tail(15)
y = range(len(top15))
ax2.barh(y, top15['PIE_next_pred'], height=0.4, label='PIE predicho',
         align='center', color='steelblue', alpha=0.8)
ax2.barh([yi + 0.4 for yi in y], top15['PIE_next'], height=0.4,
         label='PIE real (2024-25)', align='center', color='tomato', alpha=0.7)
ax2.set_yticks([yi + 0.2 for yi in y])
ax2.set_yticklabels(
    [r['PLAYER_NAME_base'].split()[-1] for _, r in top15.iterrows()],
    fontsize=8
)
ax2.set_xlabel('PIE')
ax2.set_title('Top 15: PIE predicho vs real')
ax2.legend(fontsize=8)
ax2.axvline(mediana_pie_real, color='gray', linestyle=':', linewidth=1, label='Mediana PIE real')

plt.tight_layout()
plt.show()""", 'code-15'))

# ─── md-12 ─────────────────────────────────────────────────────────────────
cells.append(md("## 12. Guardado del ranking final", 'md-12'))

cells.append(code("""df_ranking = (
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
df_ranking.index += 1

out_path = DATA_PROC / 'paso_06_ranking_moneyball.csv'
df_ranking.to_csv(out_path)
print(f'Ranking guardado: {out_path}')
print(f'Total jugadores: {len(df_ranking)}')
print()
print('Vista previa Top 10:')
df_ranking[['PLAYER_NAME_base', 'position', 'age_group', 'salary_M',
            'salary_tier', 'PIE', 'PIE_next_pred', 'PIE_next', 'value_score']].head(10)""", 'code-16'))

# ─── md-13 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 13. Conclusiones del Paso 6

### Rankings generados

| Segmentación | Descripción |
|---|---|
| **Global** | Top-20 de todos los jugadores de 2023-24 |
| **Por posición** | Top-20 independiente para PG, SG, SF, PF, C |
| **Por edad** | Top-20 para 19-23 / 24-28 / 29-33 / 34+ |
| **Por salario** | Top-20 para cada tramo (minimum, rotation, starter, star, max) |
| **Posición × Edad** | Top-20 cruzado, ej. mejores bases de 19-23 años |
| **Posición × Salario** | Top-20 cruzado, ej. mejores pivots de contrato mínimo |

### Patrón Moneyball

- Los contratos **minimum** y **rotation** dominan el Top-20 global.
- Los jugadores **19-23** con rendimiento positivo son los activos de mayor potencial:
  bajo salario actual y horizonte de mejora amplio.
- Los contratos **max** rara vez aparecen: el salario consume el 35-47% del cap.

### Limitaciones

| Limitación | Impacto |
|---|---|
| Sin datos de salario 2024-25 | El value_score usa salarios 2023-24 |
| Posición ausente para 2024-25 | Rankings cruzados solo disponibles para el set de train/predicción 2023-24 |
| Muestra corta (3 temporadas) | Los CV tienen solo 2 folds |""", 'md-13'))

nb.cells = cells
with open('notebooks/paso_06_value_score_ranking.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('paso_06 CREADO OK')
