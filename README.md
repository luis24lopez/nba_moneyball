# PFM Moneyball NBA – Repo SIMPLE (para alumnos)

Este repositorio está pensado para que podáis avanzar **sin pelearos con packaging**.
Solo tiene:
- 1 fichero Python: `moneyball_lib.py` (funciones/clases reutilizables)
- 1 notebook guía: `notebooks/Moneyball_step_by_step.ipynb` (paso a paso)

## 0) Crear entorno e instalar dependencias
En la carpeta del repo:

### Windows (CMD)
```bat
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Mac/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1) Abrir el notebook y seguirlo
```bash
jupyter notebook
```

Abrir:
- `notebooks/Moneyball_step_by_step.ipynb`

## 2) Dónde poner los salarios
Colocar un CSV en:
- `data/external/salaries.csv`

Columnas esperadas:
- `PLAYER_ID` (int)
- `SEASON` (string, p.ej. `2023-24`)
- `SALARY` (float/int)
Opcional:
- `TEAM_ID` (int) si el salario depende del equipo.

El notebook incluye el join.

## Nota
- Si NBA Stats os da errores por “rate limit”, subid el `sleep` en el notebook (por defecto es conservador).
