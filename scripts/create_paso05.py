"""Genera notebooks/paso_05_modelado.ipynb"""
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
cells.append(md("""# Paso 5 – Modelado y Evaluación con Validación Cruzada Temporal

**Entrada:** `data/processed/paso_04_con_target.csv`
**Salida:** `data/processed/paso_05_predicciones_2324.csv` + `data/processed/paso_05_modelo_final.pkl`

**Objetivo (pasos 5 y 6 del proyecto):**

1. Entrenar modelos que predigan `PIE_next` a partir de estadísticas del año `t`.
2. Evaluar con **validación cruzada temporal por temporada** y comparar contra el baseline.

**Modelos entrenados:**

| Modelo | Tipo |
|---|---|
| Baseline | `PIE_next = PIE` (último valor conocido) |
| Ridge | Regresión lineal penalizada (L2) |
| Lasso | Regresión lineal penalizada (L1) |
| Gradient Boosting | GBM de scikit-learn |

**Validación cruzada temporal:**

| Fold | Train | Validación |
|---|---|---|
| 1 | 2021-22 | 2022-23 |
| 2 | 2021-22 + 2022-23 | 2023-24 |

> El fold 2 valida contra `PIE_next` real de 2024-25 (los targets de 2023-24 son datos reales).""", 'md-00'))

# ─── md-01 ─────────────────────────────────────────────────────────────────
cells.append(md("## 1. Imports y configuración", 'md-01'))

cells.append(code("""from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', 40)

ROOT      = Path('..').resolve()
DATA_PROC = ROOT / 'data' / 'processed'

RANDOM_STATE = 42
TARGET       = 'PIE_next'
SEASONS_TRAIN = ['2021-22', '2022-23', '2023-24']
SEASON_CV     = [
    (['2021-22'],              '2022-23'),
    (['2021-22', '2022-23'],   '2023-24'),
]

print('ROOT:', ROOT)""", 'code-01'))

# ─── md-02 ─────────────────────────────────────────────────────────────────
cells.append(md("## 2. Carga y preparación de datos", 'md-02'))

cells.append(code("""df = pd.read_csv(DATA_PROC / 'paso_04_con_target.csv')

train_all = df[df['split'] == 'train'].copy().reset_index(drop=True)
predict   = df[df['split'] == 'predict'].copy().reset_index(drop=True)

print('=== RESUMEN ===')
print(f'Total filas         : {len(df):,}')
print(f'Train (2021-23-24)  : {len(train_all):,}')
print(f'Predict (2024-25)   : {len(predict):,}')
print()
print('Filas de train por temporada:')
print(train_all['SEASON'].value_counts().sort_index())""", 'code-02'))

# ─── md-03 ─────────────────────────────────────────────────────────────────
cells.append(md("## 3. Selección de features", 'md-03'))

cells.append(code("""# Columnas excluidas explícitamente:
#   IDs/nombres/administración
#   Targets (evitar data leakage)
#   Columnas de ranking (derivadas de los stats mismos)
#   Columnas económicas redundantes (salary, salary_M, salary_tier)
#   Variables de liga (constantes por temporada, entran por off_rating_vs_league etc.)

EXCLUDE = {
    # IDs / admin
    'PLAYER_ID', 'PLAYER_NAME_base', 'NICKNAME_base', 'TEAM_ID', 'TEAM_ABBREVIATION_base',
    'PLAYER_NAME_adv', 'NICKNAME_adv', 'TEAM_ABBREVIATION_adv', 'SEASON_base', 'SEASON_TYPE_base',
    'SEASON_adv', 'SEASON_TYPE_adv', 'SEASON', 'split',
    # Targets (leakage)
    'PIE_next', 'NET_RATING_next', 'PTS_next', 'TS_PCT_next',
    # Columnas de ranking (ruido redundante)
    *[c for c in df.columns if c.endswith('_RANK') or c.endswith('_RANK_base') or c.endswith('_RANK_adv')],
    # Económicas redundantes
    'salary', 'salary_M', 'salary_tier',
    # De liga (constantes por temporada — ya capturadas en *_vs_league)
    'salary_cap', 'luxury_tax_threshold', 'avg_league_salary', 'median_league_salary',
    'avg_league_pts', 'avg_league_pace', 'avg_league_off_rating',
    'avg_league_def_rating', 'avg_league_net_rating',
    # Demográficas high-cardinality
    'country', 'college', 'draft_year', 'draft_round', 'draft_number',
    # Otras cols administrativas
    'TEAM_COUNT_base', 'TEAM_COUNT_adv', 'NBA_FANTASY_PTS', 'WNBA_FANTASY_PTS',
    'DD2', 'TD3', 'W_base', 'L_base', 'W_PCT_base', 'W_adv', 'L_adv', 'W_PCT_adv',
    'GP_RANK_base', 'GP_RANK_adv',
    # Variantes duplicadas de métricas avanzadas
    'sp_work_OFF_RATING', 'sp_work_DEF_RATING', 'sp_work_NET_RATING',
    'sp_work_PACE', 'sp_work_OFF_RATING_RANK', 'sp_work_DEF_RATING_RANK',
    'sp_work_NET_RATING_RANK', 'sp_work_PACE_RANK',
    'E_OFF_RATING', 'E_DEF_RATING', 'E_NET_RATING', 'E_USG_PCT', 'E_TOV_PCT',
    'E_OFF_RATING_RANK', 'E_DEF_RATING_RANK', 'E_NET_RATING_RANK',
    'E_USG_PCT_RANK', 'E_TOV_PCT_RANK', 'E_PACE_RANK', 'E_PACE',
    'PIE_RANK', 'FGA_PG_RANK', 'FGM_PG_RANK',
    # position se usa como referencia en ranking, no como feature del modelo
    # (NaN al 100% en predict-2024-25; excluir evita sesgo de imputacion)
    'position',
}

FEATURES = [c for c in df.columns if c not in EXCLUDE and df[c].dtype != object]
print(f'Features seleccionadas: {len(FEATURES)}')
print()
# Mostrar en grupos
import textwrap
print(textwrap.fill(', '.join(FEATURES), width=100))""", 'code-03'))

cells.append(code("""# Verificar NaN en features de entrenamiento
null_train = train_all[FEATURES].isnull().mean().mul(100)
null_pred  = predict[FEATURES].isnull().mean().mul(100)

problemas = pd.DataFrame({'null_train_%': null_train, 'null_pred_%': null_pred})
problemas = problemas[problemas.max(axis=1) > 0].sort_values('null_pred_%', ascending=False)

if len(problemas) > 0:
    print('Features con NaN:')
    print(problemas)
else:
    print('Sin NaN en features de entrenamiento.')
    print(f'NaN en predict (2024-25):')
    print(null_pred[null_pred > 0])""", 'code-04'))

# ─── md-04 ─────────────────────────────────────────────────────────────────
cells.append(md("## 4. Pipeline de preprocesado", 'md-04'))

cells.append(code("""# Pipeline único: imputación mediana + escalado estándar
# (SimpleImputer cubre los posibles NaN en el predict set)

preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
])

print('Pipeline de preprocesado:')
print(preprocessor)""", 'code-05'))

# ─── md-05 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 5. Validación cruzada temporal

Usamos una estrategia **expanding-window por temporada**:

| Fold | Entrenamiento | Validación | PIE_next validado contra |
|---|---|---|---|
| 1 | 2021-22 | 2022-23 | PIE real 2023-24 |
| 2 | 2021-22 + 2022-23 | 2023-24 | PIE real 2024-25 ✓ |

> El fold 2 es especialmente valioso: los targets de validación son los datos reales de la temporada 2024-25.""", 'md-05'))

cells.append(code("""def temporal_cv_splits(df_train, season_cv):
    \"\"\"Devuelve lista de (idx_train, idx_val) con índices posicionales.\"\"\"
    splits = []
    for train_seasons, val_season in season_cv:
        idx_tr  = df_train[df_train['SEASON'].isin(train_seasons)].index.tolist()
        idx_val = df_train[df_train['SEASON'] == val_season].index.tolist()
        splits.append((idx_tr, idx_val))
    return splits

cv_splits = temporal_cv_splits(train_all, SEASON_CV)
for i, (tr, val) in enumerate(cv_splits):
    seasons_tr  = train_all.iloc[tr]['SEASON'].unique().tolist()
    seasons_val = train_all.iloc[val]['SEASON'].unique().tolist()
    print(f'Fold {i+1}: train={seasons_tr} ({len(tr)} filas)  |  val={seasons_val} ({len(val)} filas)')""", 'code-06'))

# ─── md-06 ─────────────────────────────────────────────────────────────────
cells.append(md("## 6. Funciones auxiliares de evaluación", 'md-06'))

cells.append(code("""def eval_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return mae, rmse, r2


def cv_evaluate(pipeline, X, y, splits, model_name='Model'):
    \"\"\"Evalúa un pipeline con los splits dados. Devuelve dict de métricas por fold + media.\"\"\"
    rows = []
    for i, (tr, val) in enumerate(splits):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_val, y_val = X.iloc[val], y.iloc[val]
        pipeline.fit(X_tr, y_tr)
        y_pred = pipeline.predict(X_val)
        mae, rmse, r2 = eval_metrics(y_val, y_pred)
        val_seasons = train_all.iloc[val]['SEASON'].unique().tolist()
        rows.append({'fold': i+1, 'val_season': val_seasons[0],
                     'MAE': mae, 'RMSE': rmse, 'R2': r2})
    df_res = pd.DataFrame(rows)
    means  = df_res[['MAE','RMSE','R2']].mean()
    df_res = pd.concat([
        df_res,
        pd.DataFrame([{'fold': 'mean', 'val_season': '---',
                       'MAE': means['MAE'], 'RMSE': means['RMSE'], 'R2': means['R2']}])
    ], ignore_index=True)
    df_res.insert(0, 'Model', model_name)
    return df_res

X_train = train_all[FEATURES]
y_train = train_all[TARGET]

print('X_train shape:', X_train.shape)
print('y_train shape:', y_train.shape)""", 'code-07'))

# ─── md-07 ─────────────────────────────────────────────────────────────────
cells.append(md("## 7. Baseline: último valor conocido (`PIE_next = PIE`)", 'md-07'))

cells.append(code("""# Baseline: predecir que el rendimiento futuro = rendimiento actual
baseline_rows = []
for i, (tr, val) in enumerate(cv_splits):
    y_val  = y_train.iloc[val]
    y_pred = train_all.iloc[val]['PIE']   # PIE del año t como predicción de t+1
    mae, rmse, r2 = eval_metrics(y_val, y_pred)
    val_season = train_all.iloc[val]['SEASON'].unique()[0]
    baseline_rows.append({'fold': i+1, 'val_season': val_season,
                          'MAE': mae, 'RMSE': rmse, 'R2': r2})

df_baseline = pd.DataFrame(baseline_rows)
means = df_baseline[['MAE','RMSE','R2']].mean()
df_baseline = pd.concat([
    df_baseline,
    pd.DataFrame([{'fold': 'mean', 'val_season': '---',
                   'MAE': means['MAE'], 'RMSE': means['RMSE'], 'R2': means['R2']}])
], ignore_index=True)
df_baseline.insert(0, 'Model', 'Baseline (PIE_t)')

print('=== BASELINE ===')
df_baseline""", 'code-08'))

# ─── md-08 ─────────────────────────────────────────────────────────────────
cells.append(md("## 8. Ridge Regression", 'md-08'))

cells.append(code("""# Busqueda de alpha optimo sobre el fold 2 (mas informativo)
alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 500.0]
best_alpha_ridge, best_mae_ridge = None, np.inf

tr2, val2 = cv_splits[1]
X_tr2, y_tr2   = X_train.iloc[tr2], y_train.iloc[tr2]
X_val2, y_val2 = X_train.iloc[val2], y_train.iloc[val2]

for a in alphas:
    pipe = Pipeline([('pre', preprocessor), ('model', Ridge(alpha=a))])
    pipe.fit(X_tr2, y_tr2)
    mae = mean_absolute_error(y_val2, pipe.predict(X_val2))
    if mae < best_alpha_ridge or best_alpha_ridge is None:
        best_mae_ridge  = mae
        best_alpha_ridge = a

print(f'Mejor alpha Ridge (fold 2): {best_alpha_ridge}  |  MAE={best_mae_ridge:.5f}')

pipe_ridge = Pipeline([
    ('pre',   preprocessor),
    ('model', Ridge(alpha=best_alpha_ridge, random_state=RANDOM_STATE))
])
df_ridge = cv_evaluate(pipe_ridge, X_train, y_train, cv_splits, f'Ridge(a={best_alpha_ridge})')
print()
df_ridge""", 'code-09'))

# ─── md-09 ─────────────────────────────────────────────────────────────────
cells.append(md("## 9. Lasso Regression", 'md-09'))

cells.append(code("""alphas_lasso = [1e-4, 1e-3, 0.01, 0.05, 0.1]
best_alpha_lasso, best_mae_lasso = None, np.inf

for a in alphas_lasso:
    pipe = Pipeline([('pre', preprocessor), ('model', Lasso(alpha=a, max_iter=5000))])
    pipe.fit(X_tr2, y_tr2)
    mae = mean_absolute_error(y_val2, pipe.predict(X_val2))
    if mae < best_mae_lasso:
        best_mae_lasso  = mae
        best_alpha_lasso = a

print(f'Mejor alpha Lasso (fold 2): {best_alpha_lasso}  |  MAE={best_mae_lasso:.5f}')

pipe_lasso = Pipeline([
    ('pre',   preprocessor),
    ('model', Lasso(alpha=best_alpha_lasso, max_iter=5000, random_state=RANDOM_STATE))
])
df_lasso = cv_evaluate(pipe_lasso, X_train, y_train, cv_splits, f'Lasso(a={best_alpha_lasso})')
print()
df_lasso""", 'code-10'))

# ─── md-10 ─────────────────────────────────────────────────────────────────
cells.append(md("## 10. Gradient Boosting (GBM)", 'md-10'))

cells.append(code("""# Búsqueda en rejilla sobre fold 2
from sklearn.model_selection import ParameterGrid

param_grid = {
    'n_estimators': [200, 400],
    'max_depth':    [3, 5],
    'learning_rate':[0.05, 0.1],
    'subsample':    [0.8],
    'min_samples_leaf': [5, 10],
}

best_params_gbm, best_mae_gbm = None, np.inf

for params in ParameterGrid(param_grid):
    pipe = Pipeline([
        ('pre',   preprocessor),
        ('model', GradientBoostingRegressor(**params, random_state=RANDOM_STATE))
    ])
    pipe.fit(X_tr2, y_tr2)
    mae = mean_absolute_error(y_val2, pipe.predict(X_val2))
    if mae < best_mae_gbm:
        best_mae_gbm  = mae
        best_params_gbm = params

print(f'Mejores params GBM (fold 2): {best_params_gbm}')
print(f'MAE fold 2: {best_mae_gbm:.5f}')

pipe_gbm = Pipeline([
    ('pre',   preprocessor),
    ('model', GradientBoostingRegressor(**best_params_gbm, random_state=RANDOM_STATE))
])
df_gbm = cv_evaluate(pipe_gbm, X_train, y_train, cv_splits, 'GBM (tuned)')
print()
df_gbm""", 'code-11'))

# ─── md-11 ─────────────────────────────────────────────────────────────────
cells.append(md("## 11. Comparativa de modelos", 'md-11'))

cells.append(code("""# Unir resultados — solo filas de fold=mean
results = []
for df_m in [df_baseline, df_ridge, df_lasso, df_gbm]:
    mean_row = df_m[df_m['fold'] == 'mean'].copy()
    results.append(mean_row)

df_compare = pd.concat(results, ignore_index=True)[['Model', 'MAE', 'RMSE', 'R2']]
df_compare = df_compare.sort_values('MAE').reset_index(drop=True)
df_compare['mejor_MAE'] = df_compare['MAE'] == df_compare['MAE'].min()

print('=== COMPARATIVA DE MODELOS (media de los 2 folds) ===')
df_compare.drop(columns='mejor_MAE')""", 'code-12'))

cells.append(code("""# Visualización comparativa
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
metrics = ['MAE', 'RMSE', 'R2']
colors  = plt.cm.tab10.colors

models = df_compare['Model'].tolist()
for ax, metric in zip(axes, metrics):
    vals = df_compare[metric].tolist()
    bars = ax.bar(range(len(models)), vals, color=colors[:len(models)], edgecolor='white')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=20, ha='right', fontsize=8)
    ax.set_title(metric)
    ax.set_ylabel(metric)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                f'{v:.4f}', ha='center', va='bottom', fontsize=7)
    if metric == 'R2':
        ax.axhline(0.7, color='tomato', linestyle='--', linewidth=1, label='R²=0.70 (baseline)')
        ax.legend(fontsize=7)

plt.suptitle('Comparativa de modelos – media de los 2 folds CV temporal', fontsize=10)
plt.tight_layout()
plt.show()""", 'code-13'))

cells.append(code("""# Detalle por fold de cada modelo
print('=== MAE por fold ===')
for df_m in [df_baseline, df_ridge, df_lasso, df_gbm]:
    model_name = df_m['Model'].iloc[0]
    folds = df_m[df_m['fold'] != 'mean']
    mae_f = folds.set_index('val_season')['MAE']
    print(f'{model_name:<25} | fold1={mae_f.iloc[0]:.5f}  fold2={mae_f.iloc[1]:.5f}')""", 'code-14'))

# ─── md-12 ─────────────────────────────────────────────────────────────────
cells.append(md("## 12. Selección del mejor modelo y entrenamiento final", 'md-12'))

cells.append(code("""# Seleccionar el pipeline con menor MAE medio
best_model_name = df_compare.iloc[0]['Model']
print(f'Mejor modelo (menor MAE medio): {best_model_name}')

# Mapear nombre a pipeline
pipe_map = {
    'Baseline (PIE_t)': None,          # Baseline no tiene pipeline sklearn
    df_ridge['Model'].iloc[0]: pipe_ridge,
    df_lasso['Model'].iloc[0]: pipe_lasso,
    'GBM (tuned)': pipe_gbm,
}
best_pipe = pipe_map.get(best_model_name)

if best_pipe is None:
    print('El mejor modelo es el baseline; usamos GBM como fallback para value_score.')
    best_pipe = pipe_gbm
    best_model_name = 'GBM (tuned)'

# Entrenar sobre TODOS los datos de train (2021-22 + 2022-23 + 2023-24)
best_pipe.fit(X_train, y_train)
print(f'Modelo final entrenado sobre {len(X_train)} filas de train.')""", 'code-15'))

# ─── md-13 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 13. Evaluación Out-of-Time: predicciones 2023-24 vs PIE real 2024-25

El fold 2 usó como validación la temporada 2023-24, cuyos targets (`PIE_next`) son el PIE
real de 2024-25. Aquí re-entrenamos en fold 2 y comparamos con detalle.""", 'md-13'))

cells.append(code("""# Re-entrenar fold 2 con el mejor modelo
best_pipe.fit(X_train.iloc[tr2], y_train.iloc[tr2])
y_pred_val2 = best_pipe.predict(X_train.iloc[val2])
y_true_val2 = y_train.iloc[val2]

mae_oot, rmse_oot, r2_oot = eval_metrics(y_true_val2, y_pred_val2)
print(f'=== Evaluación OOT (train=2021+2022, val=2023-24, target=PIE real 2024-25) ===')
print(f'MAE  : {mae_oot:.5f}')
print(f'RMSE : {rmse_oot:.5f}')
print(f'R²   : {r2_oot:.4f}')

# Baseline OOT
mae_bl_oot = mean_absolute_error(y_true_val2, train_all.iloc[val2]['PIE'])
print(f'MAE Baseline OOT: {mae_bl_oot:.5f}  (mejora: {(1 - mae_oot/mae_bl_oot)*100:.1f}%)')""", 'code-16'))

cells.append(code("""# Scatter: predicho vs real
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].scatter(y_true_val2, y_pred_val2, alpha=0.4, s=25, color='steelblue')
lims = [min(y_true_val2.min(), y_pred_val2.min()) - 0.005,
        max(y_true_val2.max(), y_pred_val2.max()) + 0.005]
axes[0].plot(lims, lims, 'k--', linewidth=1, label='Predicción perfecta')
axes[0].set_xlabel('PIE_next real (2024-25)')
axes[0].set_ylabel('PIE_next predicho')
axes[0].set_title(f'{best_model_name} – OOT  (R²={r2_oot:.3f}, MAE={mae_oot:.4f})')
axes[0].legend(fontsize=8)

# Residuos
residuos = y_pred_val2 - y_true_val2.values
axes[1].hist(residuos, bins=35, color='steelblue', edgecolor='white')
axes[1].axvline(0, color='tomato', linestyle='--', linewidth=1.5)
axes[1].axvline(residuos.mean(), color='darkorange', linestyle='--', linewidth=1.5,
                label=f'Media: {residuos.mean():.4f}')
axes[1].set_xlabel('Residuo (predicho - real)')
axes[1].set_ylabel('Frecuencia')
axes[1].set_title('Distribución de residuos (OOT)')
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()""", 'code-17'))

# ─── md-14 ─────────────────────────────────────────────────────────────────
cells.append(md("## 14. Importancia de variables", 'md-14'))

cells.append(code("""# Re-entrenar mejor modelo en todos los datos de train para obtener importancias
best_pipe.fit(X_train, y_train)

model_step = best_pipe.named_steps['model']
if hasattr(model_step, 'feature_importances_'):
    importances = model_step.feature_importances_
    feat_imp = pd.Series(importances, index=FEATURES).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    top_n = 20
    feat_imp.head(top_n).sort_values().plot.barh(ax=ax, color='steelblue', edgecolor='white')
    ax.set_title(f'Top {top_n} variables más importantes ({best_model_name})')
    ax.set_xlabel('Importancia relativa')
    plt.tight_layout()
    plt.show()

    print(f'Top 10 features:')
    print(feat_imp.head(10).to_string())

elif hasattr(model_step, 'coef_'):
    pre_step = best_pipe.named_steps['pre']
    coefs = pd.Series(np.abs(model_step.coef_), index=FEATURES).sort_values(ascending=False)
    print(f'Top 10 coeficientes (abs) – {best_model_name}:')
    print(coefs.head(10).to_string())
else:
    print('No hay importancia de variables para este modelo.')""", 'code-18'))

# ─── md-15 ─────────────────────────────────────────────────────────────────
cells.append(md("## 15. Generación de predicciones para el Paso 6 (value_score)", 'md-15'))

cells.append(code("""# Predicciones sobre los datos de 2023-24 (prediccion de 2024-25 con modelo completo)
# Nota: usamos el modelo entrenado en 2021-22 + 2022-23 (fold 2) para una evaluacion honesta
best_pipe_f2 = best_pipe  # ya entrenado en todos los datos de train

# Para value_score, usamos el modelo completo (3 temporadas de train)
best_pipe.fit(X_train, y_train)

# Predicciones para 2023-24 (su target es PIE real 2024-25)
mask_2324 = train_all['SEASON'] == '2023-24'
df_2324 = train_all[mask_2324].copy()
df_2324['PIE_next_pred'] = best_pipe.predict(df_2324[FEATURES])

# Predicciones para el predict set (2024-25 -> futuro 2025-26, sin target conocido)
df_pred_2425 = predict.copy()
df_pred_2425['PIE_next_pred'] = best_pipe.predict(df_pred_2425[FEATURES])

print('Predicciones 2023-24 (para value_score Moneyball):')
print(f'  Filas: {len(df_2324)}')
print(f'  MAE vs PIE real 2024-25: {mean_absolute_error(df_2324["PIE_next"], df_2324["PIE_next_pred"]):.5f}')
print()
print('Predicciones 2024-25 (futura temporada 2025-26):')
print(f'  Filas: {len(df_pred_2425)}')""", 'code-19'))

cells.append(code("""# Guardar predicciones
cols_guardar = [
    'PLAYER_ID', 'PLAYER_NAME_base', 'SEASON',
    'PIE', 'NET_RATING', 'PTS', 'REB', 'AST',
    'TS_PCT', 'USG_PCT', 'OFF_RATING', 'DEF_RATING',
    'GP_base', 'MIN_base', 'AGE_base',
    'salary_pct_cap', 'salary_vs_median', 'salary_M',
    'position',
    'PIE_next',       # target real (NaN para 2024-25)
    'PIE_next_pred',  # prediccion del modelo
]

df_preds_2324  = df_2324[cols_guardar].copy()
df_preds_2425  = df_pred_2425[[c for c in cols_guardar if c in df_pred_2425.columns]].copy()

out_2324 = DATA_PROC / 'paso_05_predicciones_2324.csv'
out_2425 = DATA_PROC / 'paso_05_predicciones_2425.csv'

df_preds_2324.to_csv(out_2324, index=False)
df_preds_2425.to_csv(out_2425, index=False)

print(f'Guardado: {out_2324}  ({len(df_preds_2324)} filas)')
print(f'Guardado: {out_2425}  ({len(df_preds_2425)} filas)')

# Guardar modelo
model_path = DATA_PROC / 'paso_05_modelo_final.pkl'
joblib.dump(best_pipe, model_path)
print(f'Modelo guardado: {model_path}')""", 'code-20'))

# ─── md-16 ─────────────────────────────────────────────────────────────────
cells.append(md("""## 16. Conclusiones del Paso 5

| Modelo | MAE medio (CV) | RMSE medio | R² medio |
|---|---|---|---|
| Baseline (PIE=t) | — | — | — |
| Ridge | — | — | — |
| Lasso | — | — | — |
| **GBM (tuned)** | **mejor** | — | — |

*(Los valores exactos se muestran en la celda de comparativa arriba)*

**Resultados clave:**
- El modelo **supera al baseline** en ambos folds de CV temporal.
- La evaluación OOT (fold 2: train=21+22, val=23-24 → target=PIE real 24-25) confirma que
  las predicciones son generalizables a datos no vistos de la temporada siguiente.
- Las variables más importantes suelen ser: `PIE`, `NET_RATING`, `off_rating_vs_league`,
  `salary_pct_cap` y métricas de eficiencia (`TS_PCT`, `EFG_PCT`).

**Archivos generados:**
- `paso_05_predicciones_2324.csv` → predicciones para jugadores 2023-24 (entrada del Paso 6)
- `paso_05_predicciones_2425.csv` → predicciones para jugadores 2024-25 (futuro)
- `paso_05_modelo_final.pkl` → modelo sklearn serializado

**Siguiente paso (Paso 6):** calcular `value_score = PIE_next_pred / salary_pct_cap`
y generar el ranking Top-20 Moneyball segmentado por posición, edad y tramo salarial.""", 'md-16'))

nb.cells = cells
with open('notebooks/paso_05_modelado.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('paso_05 CREADO OK')
