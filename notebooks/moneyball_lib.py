"""moneyball_lib.py

Biblioteca SIMPLE para el PFM Moneyball NBA:
- Descarga de datos con `nba_api`
- Construcción de un dataset player-season-team
- (Opcional) descarga On/Off y Lineups
- Utilidades para unir salarios externos

Diseño:
- 1 solo fichero .py para no complicar imports/packaging.
- El notebook `Moneyball_step_by_step.ipynb` guía el flujo.

Notas de compatibilidad:
- `nba_api` cambia a veces nombres de parámetros (p.ej. league_id vs league_id_nullable).
- Aquí usamos introspección para enviar solo kwargs soportados por cada endpoint.
"""

from __future__ import annotations

import inspect
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# --- Endpoints core ---
from nba_api.stats.endpoints import (
    leaguedashplayerstats,
    leaguedashplayerbiostats,
    leaguedashptstats,
    leaguehustlestatsplayer,
    leaguedashplayerptshot,
    leaguedashplayershotlocations,
)

# --- Endpoints on/off + lineups (opcionales) ---
try:
    from nba_api.stats.endpoints import teamplayeronoffsummary, teamdashlineups
    HAS_ONOFF_LINEUPS = True
except Exception:
    HAS_ONOFF_LINEUPS = False

from nba_api.stats.static import teams as static_teams


# -------------------------
# Configuración / rutas
# -------------------------

@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def external(self) -> Path:
        return self.data / "external"

    @property
    def final(self) -> Path:
        return self.data / "final"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def season_str(start_year: int) -> str:
    """Convierte 2019 -> '2019-20'."""
    return f"{start_year}-{str((start_year + 1) % 100).zfill(2)}"


def _sleep(min_s: float, max_s: float) -> None:
    time.sleep(random.uniform(min_s, max_s))


def _filter_kwargs_for_endpoint(endpoint_cls, kwargs: Dict) -> Dict:
    """Filtra/renombra kwargs según la firma del endpoint (compatibilidad entre versiones)."""
    sig = inspect.signature(endpoint_cls.__init__)
    params = sig.parameters

    out = dict(kwargs)

    # --- Mapeos de nombres frecuentes ---
    # league_id -> league_id_nullable si aplica
    if "league_id" in out and "league_id" not in params and "league_id_nullable" in params:
        out["league_id_nullable"] = out["league_id"]
        out.pop("league_id", None)

    # season_type_all_star -> season_type_nullable si aplica
    if "season_type_all_star" in out and "season_type_all_star" not in params and "season_type_nullable" in params:
        out["season_type_nullable"] = out["season_type_all_star"]
        out.pop("season_type_all_star", None)

    # per_mode_detailed -> per_mode_simple si aplica
    if "per_mode_detailed" in out and "per_mode_detailed" not in params and "per_mode_simple" in params:
        out["per_mode_simple"] = out["per_mode_detailed"]
        out.pop("per_mode_detailed", None)

    # per_mode_time <-> per_mode_simple (algunos endpoints hustle usan per_mode_time)
    if "per_mode_time" in out and "per_mode_time" not in params and "per_mode_simple" in params:
        out["per_mode_simple"] = out["per_mode_time"]
        out.pop("per_mode_time", None)

    # Filtra solo lo soportado
    filtered = {k: v for k, v in out.items() if k in params}
    return filtered


def call_endpoint(endpoint_cls, retries: int = 5, sleep: Tuple[float, float] = (0.7, 1.3), **kwargs):
    """Llama a un endpoint con reintentos simples."""
    last_err = None
    for attempt in range(retries):
        try:
            _sleep(*sleep)
            filtered = _filter_kwargs_for_endpoint(endpoint_cls, kwargs)
            return endpoint_cls(**filtered)
        except Exception as e:
            last_err = e
            # backoff suave
            time.sleep(min(2.0 + attempt, 10.0))
    raise last_err


def save_df(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False, compression="gzip")


def load_df(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip")


def add_keys(df: pd.DataFrame, season: str, season_type: str) -> pd.DataFrame:
    df = df.copy()
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type
    return df


# -------------------------
# 1) Descarga CORE
# -------------------------

DEFAULT_MEASURE_TYPES = ["Base", "Advanced"]
DEFAULT_PER_MODES = ["Totals", "Per100Possessions"]
DEFAULT_PT_MEASURES = ["Drives", "Passing", "Defense", "SpeedDistance"]

def download_core(
    root_dir: str | Path,
    seasons: Sequence[str],
    season_type: str = "Regular Season",
    measure_types: Sequence[str] = DEFAULT_MEASURE_TYPES,
    per_modes: Sequence[str] = DEFAULT_PER_MODES,
    pt_measures: Sequence[str] = DEFAULT_PT_MEASURES,
    include_bio: bool = True,
    include_tracking: bool = True,
    include_hustle: bool = True,
    include_shooting_profiles: bool = True,
    overwrite: bool = False,
    sleep: Tuple[float, float] = (0.7, 1.3),
) -> None:
    """Descarga datasets core en CSV.gz dentro de `data/raw/`.

    Estructura:
    data/raw/core/<season>/LDPS__<measure>__<permode>.csv.gz
    data/raw/core/<season>/BIO.csv.gz
    data/raw/core/<season>/PT__<pt_measure>.csv.gz
    data/raw/core/<season>/HUSTLE.csv.gz
    data/raw/core/<season>/PTSHOT.csv.gz
    data/raw/core/<season>/SHOTLOC.csv.gz
    """
    paths = Paths(Path(root_dir))

    for season in seasons:
        season_dir = ensure_dir(paths.raw / "core" / season)

        # LeagueDashPlayerStats
        for per_mode in per_modes:
            for measure in measure_types:
                out_path = season_dir / f"LDPS__{measure}__{per_mode}.csv.gz"
                if out_path.exists() and not overwrite:
                    continue

                ep = call_endpoint(
                    leaguedashplayerstats.LeagueDashPlayerStats,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_detailed=per_mode,
                    measure_type_detailed_defense=measure,
                    league_id="00",  # se filtra si no aplica
                )
                dfs = ep.get_data_frames()
                if not dfs:
                    continue
                df = add_keys(dfs[0], season, season_type)
                save_df(df, out_path)

        # Bio
        if include_bio:
            out_path = season_dir / "BIO.csv.gz"
            if (not out_path.exists()) or overwrite:
                ep = call_endpoint(
                    leaguedashplayerbiostats.LeagueDashPlayerBioStats,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_detailed="Totals",
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    save_df(df, out_path)

        # Tracking (player tracking aggregated)
        if include_tracking:
            for pt_measure in pt_measures:
                out_path = season_dir / f"PT__{pt_measure}.csv.gz"
                if out_path.exists() and not overwrite:
                    continue
                ep = call_endpoint(
                    leaguedashptstats.LeagueDashPtStats,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_simple="PerGame",
                    player_or_team="Player",
                    pt_measure_type=pt_measure,
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    save_df(df, out_path)

        # Hustle
        if include_hustle:
            out_path = season_dir / "HUSTLE.csv.gz"
            if (not out_path.exists()) or overwrite:
                # Algunos endpoints usan per_mode_time en vez de per_mode_simple
                ep = call_endpoint(
                    leaguehustlestatsplayer.LeagueHustleStatsPlayer,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_time="PerGame",
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    save_df(df, out_path)

        # Shooting profiles
        if include_shooting_profiles:
            ptshot_path = season_dir / "PTSHOT.csv.gz"
            if (not ptshot_path.exists()) or overwrite:
                ep = call_endpoint(
                    leaguedashplayerptshot.LeagueDashPlayerPtShot,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_simple="PerGame",
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    save_df(df, ptshot_path)

            shotloc_path = season_dir / "SHOTLOC.csv.gz"
            if (not shotloc_path.exists()) or overwrite:
                ep = call_endpoint(
                    leaguedashplayershotlocations.LeagueDashPlayerShotLocations,
                    sleep=sleep,
                    season=season,
                    season_type_all_star=season_type,
                    per_mode_simple="PerGame",
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    save_df(df, shotloc_path)


# -------------------------
# 2) Build CORE dataset
# -------------------------

CORE_KEYS = ["SEASON", "SEASON_TYPE", "PLAYER_ID", "TEAM_ID"]

def _prefix_non_key_columns(df: pd.DataFrame, prefix: str, keys: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    rename = {}
    for c in df.columns:
        if c in keys:
            continue
        rename[c] = f"{prefix}__{c}"
    return df.rename(columns=rename)

def build_core_dataset(
    root_dir: str | Path,
    seasons: Sequence[str],
    out_name: str = "core_player_season_team.csv.gz",
) -> pd.DataFrame:
    """Lee `data/raw/core/<season>/*.csv.gz`, los fusiona y guarda en `data/processed/`."""
    paths = Paths(Path(root_dir))
    out_path = paths.processed / out_name
    ensure_dir(out_path.parent)

    all_seasons = []

    for season in seasons:
        season_dir = paths.raw / "core" / season
        if not season_dir.exists():
            continue

        files = sorted(season_dir.glob("*.csv.gz"))
        if not files:
            continue

        merged = None
        for fp in files:
            df = load_df(fp)

            # detecta keys disponibles
            keys = [k for k in CORE_KEYS if k in df.columns]
            if "PLAYER_ID" not in keys or "TEAM_ID" not in keys:
                # si no tiene keys mínimas, salta
                continue

            prefix = fp.stem.replace(".csv", "")  # por si acaso
            df2 = _prefix_non_key_columns(df, prefix, keys)

            merged = df2 if merged is None else merged.merge(df2, on=keys, how="outer")

        if merged is not None:
            all_seasons.append(merged)

    core = pd.concat(all_seasons, ignore_index=True) if all_seasons else pd.DataFrame()
    save_df(core, out_path)

    # Enriquecimiento equipo (nombre)
    try:
        team_dim = pd.DataFrame(static_teams.get_teams()).rename(columns={"id": "TEAM_ID", "full_name": "TEAM_FULL_NAME"})
        if not core.empty and "TEAM_ID" in core.columns:
            core = core.merge(team_dim[["TEAM_ID", "TEAM_FULL_NAME"]], on="TEAM_ID", how="left")
            save_df(core, out_path)  # re-guardar con TEAM_FULL_NAME
    except Exception:
        pass

    return core


# -------------------------
# 3) ON/OFF + LINEUPS (opcionales)
# -------------------------

def download_onoff_lineups(
    root_dir: str | Path,
    seasons: Sequence[str],
    season_type: str = "Regular Season",
    team_ids: Optional[Sequence[int]] = None,
    group_quantity: int = 5,
    overwrite: bool = False,
    sleep: Tuple[float, float] = (0.8, 1.5),
) -> None:
    """Descarga on/off summary y lineups por equipo-temporada (opcional, puede tardar)."""
    if not HAS_ONOFF_LINEUPS:
        raise RuntimeError("Tu versión de nba_api no incluye teamplayeronoffsummary/teamdashlineups.")

    paths = Paths(Path(root_dir))
    if team_ids is None:
        team_ids = [t["id"] for t in static_teams.get_teams()]

    for season in seasons:
        season_dir = ensure_dir(paths.raw / "onoff_lineups" / season)
        for team_id in tqdm(team_ids, desc=f"ON/OFF+Lineups {season}"):
            # On/Off Summary
            onoff_path = season_dir / f"TEAM_{team_id}__ONOFF.csv.gz"
            if (not onoff_path.exists()) or overwrite:
                ep = call_endpoint(
                    teamplayeronoffsummary.TeamPlayerOnOffSummary,
                    sleep=sleep,
                    team_id=team_id,
                    season=season,
                    season_type_all_star=season_type,
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    # Asegura TEAM_ID por si no viene
                    if "TEAM_ID" not in df.columns:
                        df["TEAM_ID"] = team_id
                    save_df(df, onoff_path)

            # Lineups
            lineups_path = season_dir / f"TEAM_{team_id}__LINEUPS.csv.gz"
            if (not lineups_path.exists()) or overwrite:
                ep = call_endpoint(
                    teamdashlineups.TeamDashLineups,
                    sleep=sleep,
                    team_id=team_id,
                    season=season,
                    season_type_all_star=season_type,
                    group_quantity=group_quantity,
                    league_id="00",
                )
                dfs = ep.get_data_frames()
                if dfs:
                    df = add_keys(dfs[0], season, season_type)
                    if "TEAM_ID" not in df.columns:
                        df["TEAM_ID"] = team_id
                    save_df(df, lineups_path)


def build_onoff_player_table(
    root_dir: str | Path,
    seasons: Sequence[str],
    out_name: str = "onoff_player.csv.gz",
) -> pd.DataFrame:
    """Concatena todos los TEAM_*__ONOFF.csv.gz en una tabla de jugadores."""
    paths = Paths(Path(root_dir))
    out_path = paths.processed / out_name

    rows = []
    for season in seasons:
        season_dir = paths.raw / "onoff_lineups" / season
        if not season_dir.exists():
            continue
        for fp in season_dir.glob("TEAM_*__ONOFF.csv.gz"):
            df = load_df(fp)
            rows.append(df)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    save_df(out, out_path)
    return out


# -------------------------
# 4) Salarios + merges
# -------------------------

def load_salaries_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalizaciones mínimas
    if "SEASON" in df.columns:
        df["SEASON"] = df["SEASON"].astype(str)
    return df


def merge_salaries(core_df: pd.DataFrame, salaries_df: pd.DataFrame) -> pd.DataFrame:
    """Une salarios a core_df. Usa TEAM_ID si existe en salarios, si no, une por PLAYER_ID+SEASON."""
    keys_base = ["PLAYER_ID", "SEASON"]
    keys_team = ["PLAYER_ID", "SEASON", "TEAM_ID"]

    if all(k in salaries_df.columns for k in keys_team) and all(k in core_df.columns for k in keys_team):
        return core_df.merge(salaries_df, on=keys_team, how="left")
    if all(k in salaries_df.columns for k in keys_base) and all(k in core_df.columns for k in keys_base):
        return core_df.merge(salaries_df, on=keys_base, how="left")
    raise ValueError("No se pueden unir salarios: faltan columnas en core_df o salaries_df.")


def merge_onoff(core_df: pd.DataFrame, onoff_df: pd.DataFrame) -> pd.DataFrame:
    """Une onoff_df a core_df por (SEASON, SEASON_TYPE, TEAM_ID, PLAYER_ID) si existe."""
    keys = ["SEASON", "SEASON_TYPE", "TEAM_ID", "PLAYER_ID"]
    if not all(k in onoff_df.columns for k in keys):
        # fallback si no hay TEAM_ID o SEASON_TYPE
        keys = [k for k in ["SEASON", "TEAM_ID", "PLAYER_ID"] if k in onoff_df.columns]
    if not keys:
        raise ValueError("onoff_df no tiene claves para merge.")
    # Prefijo para no pisar columnas
    df2 = onoff_df.copy()
    non_keys = [c for c in df2.columns if c not in keys]
    df2 = df2.rename(columns={c: f"ONOFF__{c}" for c in non_keys})
    return core_df.merge(df2, on=keys, how="left")

