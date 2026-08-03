"""
build_nba_dataset.py
=====================
Construit nba_predictive_flat_table_2000_2026.csv (32 colonnes, grain = joueur x saison x club)
à partir de nba_api.

⚠️ PRÉREQUIS : ce script fait des dizaines/centaines d'appels réseau vers stats.nba.com.
   - Installez d'abord : pip install nba_api pandas geopy
   - Exécutez-le en LOCAL (stats.nba.com bloque souvent les IP de datacenter/cloud).
   - Prévoyez ~45-70 minutes (throttle volontaire, 7 appels/saison).

COLONNES 100% AUTOMATISÉES :
   id_saison, nom_saison, id_club, nom_club, id_joueur, nom_joueur,
   offensive_rating, defensive_rating, net_rating, pace, clutch_win_percentage,
   conference_rank, victoires_saison, defaites_saison, minutes_continuity_percentage,
   nombre_back_to_back, nombre_3_matchs_en_4_jours, distance_voyage_km,
   age_saison, usage_percentage, minutes_totales, matchs_manques_saison,
   taille_cm, poids_kg,
   matchs_joues, minutes_par_match, pourcentage_tirs, pourcentage_3pts, pourcentage_lf,
   rebonds_offensifs, rebonds_defensifs, rebonds_totaux, passes_decisives, fautes,
   interceptions, ballons_perdus, contres, points,
   mvp_saison, nba_winner

COLONNE PROXY (heuristique statistique, PAS une donnée médicale réelle) :
   historique_tissus_mous -> calculée uniquement à partir de matchs_manques_saison
   (elle-même dérivée du champ officiel GP de nba_api). Voir build_soft_tissue_proxy().
   Un joueur est flaggé 1 s'il a manqué ≥12 matchs sur ≥2 des 3 dernières saisons.
   Seuils arbitraires, non validés empiriquement -> à calibrer si besoin en feature
   engineering (voir discussion sur la fiabilité du proxy).

NOTE distance_voyage_km : calcul simplifié ville-à-ville (great-circle, via coordonnées
   approximatives du siège de chaque franchise), pas la distance de vol réelle. Suffisant
   comme proxy de charge de déplacement pour un modèle ML, pas pour de la logistique précise.

COLONNE NON AUTOMATISABLE VIA nba_api (nécessite fichier externe) :
   nombre_all_stars_equipe -> voir merge_all_star_counts() + all_star_rosters.csv à fournir
"""

import time
import logging
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashteamstats,
    leaguedashplayerstats,
    leaguedashteamclutch,
    leaguestandingsv3,
    leaguedashplayerbiostats,
    leaguegamefinder,
)
from geopy.distance import geodesic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

START_YEAR = 2000          # saison 2000-01
END_YEAR = 2025             # saison 2025-26 (dernière saison achevée -> Knicks champions)
REQUEST_DELAY_SEC = 1.0     # throttle anti-ban. Augmentez si vous recevez des erreurs 429.
OUTPUT_PATH = "nba_predictive_flat_table_2000_2026.csv"

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(START_YEAR, END_YEAR + 1)]

# Nombre de matchs "normaux" par saison régulière (référence pour matchs_manques_saison).
# Les saisons ci-dessous dérogent au calendrier standard de 82 matchs.
GAMES_SCHEDULED_OVERRIDE = {
    "2011-12": 66,   # lockout
    "2019-20": 82,   # arrêt COVID, mais le nb de matchs JOUÉS par équipe variait (65-75) -> on garde 82 comme référence théorique, GP réel gère le reste
    "2020-21": 72,   # saison raccourcie COVID
}
DEFAULT_GAMES_SCHEDULED = 82

# Champions NBA par saison (id_saison -> nom_club exact tel que renvoyé par nba_api TEAM_NAME)
NBA_CHAMPIONS = {
    "2000-01": "Los Angeles Lakers",
    "2001-02": "Los Angeles Lakers",
    "2002-03": "San Antonio Spurs",
    "2003-04": "Detroit Pistons",
    "2004-05": "San Antonio Spurs",
    "2005-06": "Miami Heat",
    "2006-07": "San Antonio Spurs",
    "2007-08": "Boston Celtics",
    "2008-09": "Los Angeles Lakers",
    "2009-10": "Los Angeles Lakers",
    "2010-11": "Dallas Mavericks",
    "2011-12": "Miami Heat",
    "2012-13": "Miami Heat",
    "2013-14": "San Antonio Spurs",
    "2014-15": "Golden State Warriors",
    "2015-16": "Cleveland Cavaliers",
    "2016-17": "Golden State Warriors",
    "2017-18": "Golden State Warriors",
    "2018-19": "Toronto Raptors",
    "2019-20": "Los Angeles Lakers",
    "2020-21": "Milwaukee Bucks",
    "2021-22": "Golden State Warriors",
    "2022-23": "Denver Nuggets",
    "2023-24": "Boston Celtics",
    "2024-25": "Oklahoma City Thunder",
    "2025-26": "New York Knicks",
}

# MVP de la saison régulière (nom tel que renvoyé par nba_api -> PLAYER_NAME).
# Utilisé pour flaguer mvp_saison = 1 sur la ligne joueur x saison correspondante.
NBA_MVP = {
    "2000-01": "Allen Iverson",
    "2001-02": "Tim Duncan",
    "2002-03": "Tim Duncan",
    "2003-04": "Kevin Garnett",
    "2004-05": "Steve Nash",
    "2005-06": "Steve Nash",
    "2006-07": "Dirk Nowitzki",
    "2007-08": "Kobe Bryant",
    "2008-09": "LeBron James",
    "2009-10": "LeBron James",
    "2010-11": "Derrick Rose",
    "2011-12": "LeBron James",
    "2012-13": "LeBron James",
    "2013-14": "Kevin Durant",
    "2014-15": "Stephen Curry",
    "2015-16": "Stephen Curry",
    "2016-17": "Russell Westbrook",
    "2017-18": "James Harden",
    "2018-19": "Giannis Antetokounmpo",
    "2019-20": "Giannis Antetokounmpo",
    "2020-21": "Nikola Jokic",
    "2021-22": "Nikola Jokic",
    "2022-23": "Joel Embiid",
    "2023-24": "Nikola Jokic",
    "2024-25": "Shai Gilgeous-Alexander",
    "2025-26": "Shai Gilgeous-Alexander",
}


def _sleep():
    time.sleep(REQUEST_DELAY_SEC)


# --------------------------------------------------------------------------
# 1. STATS COLLECTIVES D'ÉQUIPE (offensive/defensive/net rating, pace)
# --------------------------------------------------------------------------

def get_team_advanced_stats(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Team advanced stats (Off/Def/Net Rating, Pace)")
    resp = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df = resp.get_data_frames()[0]
    _sleep()
    out = df[["TEAM_ID", "TEAM_NAME", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]].copy()
    out.columns = ["id_club", "nom_club", "offensive_rating", "defensive_rating", "net_rating", "pace"]
    out["id_saison"] = season
    return out


# --------------------------------------------------------------------------
# 2. CLUTCH WIN PERCENTAGE
# --------------------------------------------------------------------------

def get_team_clutch_stats(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Clutch win percentage")
    resp = leaguedashteamclutch.LeagueDashTeamClutch(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Base",
        per_mode_detailed="Totals",
        clutch_time="Last 5 Minutes",
        point_diff="5",
        ahead_behind="Ahead or Behind",
    )
    df = resp.get_data_frames()[0]
    _sleep()
    out = df[["TEAM_ID", "W_PCT"]].copy()
    out.columns = ["id_club", "clutch_win_percentage"]
    out["id_saison"] = season
    return out


# --------------------------------------------------------------------------
# 3. CONFERENCE RANK (classement officiel)
# --------------------------------------------------------------------------

def get_conference_rank(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Conference rank + victoires/défaites")
    resp = leaguestandingsv3.LeagueStandingsV3(season=season, season_type="Regular Season")
    df = resp.get_data_frames()[0]
    _sleep()
    # PlayoffRank est le rang au sein de la conférence dans LeagueStandingsV3
    # WINS/LOSSES sont déjà présents dans cette même réponse -> pas d'appel API en plus
    out = df[["TeamID", "PlayoffRank", "WINS", "LOSSES"]].copy()
    out.columns = ["id_club", "conference_rank", "victoires_saison", "defaites_saison"]
    out["id_saison"] = season
    return out


# --------------------------------------------------------------------------
# 4. STATS INDIVIDUELLES JOUEUR (age, usage%, minutes, matchs manqués)
# --------------------------------------------------------------------------

def get_player_advanced_stats(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Player advanced stats (USG%, Age, Min, GP)")
    resp = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="Totals",
    )
    df = resp.get_data_frames()[0]
    _sleep()

    games_ref = GAMES_SCHEDULED_OVERRIDE.get(season, DEFAULT_GAMES_SCHEDULED)

    out = df[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "AGE", "USG_PCT", "MIN", "GP"]].copy()
    out.columns = ["id_joueur", "nom_joueur", "id_club", "age_saison", "usage_percentage",
                   "minutes_totales", "gp"]
    out["matchs_manques_saison"] = (games_ref - out["gp"]).clip(lower=0)
    out = out.drop(columns=["gp"])
    out["id_saison"] = season
    return out


# --------------------------------------------------------------------------
# 4bis. STATS BOX-SCORE TRADITIONNELLES DU JOUEUR (MJ, Min, %Tirs, %3pts, %LF,
#       Off, Def, Tot, Pd, Fte, Int, Bp, Ct, Pts) — moyennes par match.
# --------------------------------------------------------------------------

def get_player_traditional_stats(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Player traditional box-score stats (per game)")
    resp = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df = resp.get_data_frames()[0]
    _sleep()

    out = df[[
        "PLAYER_ID", "TEAM_ID", "GP", "MIN", "FG_PCT", "FG3_PCT", "FT_PCT",
        "OREB", "DREB", "REB", "AST", "PF", "STL", "TOV", "BLK", "PTS",
    ]].copy()
    out.columns = [
        "id_joueur", "id_club", "matchs_joues", "minutes_par_match",
        "pourcentage_tirs", "pourcentage_3pts", "pourcentage_lf",
        "rebonds_offensifs", "rebonds_defensifs", "rebonds_totaux",
        "passes_decisives", "fautes", "interceptions", "ballons_perdus",
        "contres", "points",
    ]
    out["id_saison"] = season
    return out


# --------------------------------------------------------------------------
# 4ter. TAILLE / POIDS DU JOUEUR (bio stats, une valeur par saison — un joueur
#       peut légèrement varier de poids d'une année à l'autre, ce qui est
#       pertinent pour un modèle prenant en compte la fatigue/les blessures).
# --------------------------------------------------------------------------

def get_player_bio_stats(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Player bio stats (taille/poids)")
    resp = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
        season=season,
        season_type_all_star="Regular Season",
        per_mode_simple="PerGame",
    )
    df = resp.get_data_frames()[0]
    _sleep()

    out = df[["PLAYER_ID", "TEAM_ID", "PLAYER_HEIGHT_INCHES", "PLAYER_WEIGHT"]].copy()
    out.columns = ["id_joueur", "id_club", "taille_pouces", "poids_livres"]

    # nba_api renvoie parfois le poids en string -> conversion numérique + unités métriques
    out["poids_livres"] = pd.to_numeric(out["poids_livres"], errors="coerce")
    out["taille_pouces"] = pd.to_numeric(out["taille_pouces"], errors="coerce")
    out["taille_cm"] = round(out["taille_pouces"] * 2.54, 1)
    out["poids_kg"] = round(out["poids_livres"] * 0.453592, 1)
    out["id_saison"] = season
    return out[["id_saison", "id_club", "id_joueur", "taille_cm", "poids_kg"]]


# --------------------------------------------------------------------------
# 4quater. DENSITÉ DU CALENDRIER (back-to-backs) ET DISTANCE DE VOYAGE
#          Reconstruits à partir du calendrier réel (leaguegamefinder),
#          rien de tout ça n'est fourni tel quel par nba_api.
# --------------------------------------------------------------------------

# Coordonnées approximatives (ville de la franchise) par abréviation D'ÉQUIPE
# TELLE QU'ELLE APPARAÎT DANS LES LOGS DE MATCHS CETTE SAISON-LÀ (donc avec les
# anciennes abréviations pour les franchises qui ont déménagé pendant 2000-2026).
# Approximation : ville du siège, pas l'adresse exacte de la salle.
TEAM_COORDINATES = {
    "ATL": (33.7490, -84.3880), "BOS": (42.3601, -71.0589),
    "CHA": (35.2271, -80.8431), "CHH": (35.2271, -80.8431),  # Hornets (Charlotte, avant 2002)
    "CHI": (41.8781, -87.6298), "CLE": (41.4993, -81.6944),
    "DAL": (32.7767, -96.7970), "DEN": (39.7392, -104.9903),
    "DET": (42.3314, -83.0458), "GSW": (37.7749, -122.4194),
    "HOU": (29.7604, -95.3698), "IND": (39.7684, -86.1581),
    "LAC": (34.0522, -118.2437), "LAL": (34.0522, -118.2437),
    "MEM": (35.1495, -90.0490), "VAN": (49.2827, -123.1207),  # Grizzlies (Vancouver, 2000-01)
    "MIA": (25.7617, -80.1918), "MIL": (43.0389, -87.9065),
    "MIN": (44.9778, -93.2650), "NJN": (40.7357, -74.1724),  # Nets (New Jersey, avant 2012)
    "BKN": (40.6782, -73.9442),  # Nets (Brooklyn, depuis 2012)
    "NOH": (29.9511, -90.0715), "NOK": (35.4676, -97.5164),  # Hornets NO/OKC (saisons post-Katrina 2005-07, approximé sur OKC)
    "NOP": (29.9511, -90.0715), "NYK": (40.7128, -74.0060),
    "OKC": (35.4676, -97.5164), "SEA": (47.6062, -122.3321),  # SuperSonics (Seattle, avant 2008)
    "ORL": (28.5383, -81.3792), "PHI": (39.9526, -75.1652),
    "PHX": (33.4484, -112.0740), "POR": (45.5152, -122.6784),
    "SAC": (38.5816, -121.4944), "SAS": (29.4241, -98.4936),
    "TOR": (43.6532, -79.3832), "UTA": (40.7608, -111.8910),
    "WAS": (38.9072, -77.0369),
}

BACK_TO_BACK_MAX_REST_DAYS = 1     # match la veille -> "back-to-back"
THREE_IN_FOUR_WINDOW_DAYS = 3      # 3 matchs dans une fenêtre de 3 jours = "3 en 4 jours"


def get_team_schedule_metrics(season: str) -> pd.DataFrame:
    log.info(f"[{season}] Calendrier (back-to-backs, distance de voyage)")
    resp = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
        player_or_team_abbreviation="T",
    )
    df = resp.get_data_frames()[0]
    _sleep()

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["IS_HOME"] = df["MATCHUP"].str.contains(" vs. ")
    df["OPPONENT_ABBR"] = df["MATCHUP"].str.split(" ").str[-1]

    rows = []
    for team_id, g in df.groupby("TEAM_ID"):
        g = g.sort_values("GAME_DATE").reset_index(drop=True)
        team_abbr = g.loc[0, "TEAM_ABBREVIATION"]

        # -- back-to-backs & 3-en-4-jours --
        gaps = g["GAME_DATE"].diff().dt.days
        n_back_to_back = int((gaps == BACK_TO_BACK_MAX_REST_DAYS).sum())

        n_three_in_four = 0
        dates = g["GAME_DATE"].tolist()
        for i in range(2, len(dates)):
            if (dates[i] - dates[i - 2]).days <= THREE_IN_FOUR_WINDOW_DAYS:
                n_three_in_four += 1

        # -- distance de voyage (great-circle, ville à ville, match après match) --
        locations = []
        for _, row in g.iterrows():
            city = team_abbr if row["IS_HOME"] else row["OPPONENT_ABBR"]
            coords = TEAM_COORDINATES.get(city)
            if coords:
                locations.append(coords)

        total_km = 0.0
        for a, b in zip(locations, locations[1:]):
            if a != b:
                total_km += geodesic(a, b).km

        rows.append({
            "id_saison": season,
            "id_club": team_id,
            "nombre_back_to_back": n_back_to_back,
            "nombre_3_matchs_en_4_jours": n_three_in_four,
            "distance_voyage_km": round(total_km, 0),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 5. MINUTES CONTINUITY PERCENTAGE (roster stability d'une saison à l'autre)
#    Définition retenue (proxy standard utilisé par la presse NBA/analytics) :
#    % des minutes totales de l'équipe N-1 jouées par des joueurs encore
#    présents dans l'effectif de l'équipe en saison N.
# --------------------------------------------------------------------------

def compute_minutes_continuity(player_stats_by_season: dict) -> pd.DataFrame:
    log.info("Calcul de minutes_continuity_percentage (comparaison saison N vs N-1)")
    rows = []
    seasons_sorted = sorted(player_stats_by_season.keys())
    for i, season in enumerate(seasons_sorted):
        if i == 0:
            continue  # pas de saison précédente -> valeur manquante (NaN), première saison du dataset
        prev_season = seasons_sorted[i - 1]
        cur_df = player_stats_by_season[season]
        prev_df = player_stats_by_season[prev_season]

        for team_id, prev_team_df in prev_df.groupby("id_club"):
            total_prev_minutes = prev_team_df["minutes_totales"].sum()
            if total_prev_minutes == 0:
                continue
            cur_team_players = set(cur_df.loc[cur_df["id_club"] == team_id, "id_joueur"])
            returning_minutes = prev_team_df.loc[
                prev_team_df["id_joueur"].isin(cur_team_players), "minutes_totales"
            ].sum()
            rows.append({
                "id_saison": season,
                "id_club": team_id,
                "minutes_continuity_percentage": round(returning_minutes / total_prev_minutes, 4),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 6. PROXY "HISTORIQUE TISSUS MOUS" (à défaut de données médicales réelles)
#    nba_api ne donne AUCUN motif de blessure. Ce proxy flague un joueur
#    comme "1" s'il a manqué >= 12 matchs sur au moins 2 des 3 dernières
#    saisons (seuil arbitraire, à calibrer / remplacer par une vraie base
#    d'historique médical si vous en obtenez une, ex. Pro Sports Transactions).
# --------------------------------------------------------------------------

def build_soft_tissue_proxy(full_player_history: pd.DataFrame,
                             missed_games_threshold: int = 12,
                             seasons_window: int = 3,
                             min_flagged_seasons: int = 2) -> pd.DataFrame:
    log.info("Construction du proxy historique_tissus_mous (heuristique, PAS une donnée médicale)")
    df = full_player_history[["id_joueur", "id_saison", "matchs_manques_saison"]].drop_duplicates()
    df = df.sort_values(["id_joueur", "id_saison"])

    flagged_rows = []
    for player_id, g in df.groupby("id_joueur"):
        g = g.reset_index(drop=True)
        for idx in range(len(g)):
            window = g.iloc[max(0, idx - seasons_window + 1): idx + 1]
            n_flagged = (window["matchs_manques_saison"] >= missed_games_threshold).sum()
            flag = int(n_flagged >= min_flagged_seasons)
            flagged_rows.append({
                "id_joueur": player_id,
                "id_saison": g.loc[idx, "id_saison"],
                "historique_tissus_mous": flag,
            })
    return pd.DataFrame(flagged_rows)


# --------------------------------------------------------------------------
# 7. NOMBRE D'ALL-STARS PAR ÉQUIPE (nécessite fichier externe)
#    nba_api n'expose pas les rosters All-Star historiques. Fournissez un
#    CSV `all_star_rosters.csv` avec les colonnes : id_saison, id_joueur
#    (une ligne par joueur sélectionné All-Star cette saison-là).
#    Sources possibles à compiler manuellement : Wikipedia "List of NBA
#    All-Stars", Basketball-Reference (respectez leurs conditions d'usage
#    si vous scrapez).
# --------------------------------------------------------------------------

def merge_all_star_counts(df: pd.DataFrame, all_star_csv_path: str = "all_star_rosters.csv") -> pd.DataFrame:
    path = Path(all_star_csv_path)
    if not path.exists():
        log.warning(
            f"'{all_star_csv_path}' introuvable -> nombre_all_stars_equipe sera rempli à 0 partout. "
            "Fournissez ce fichier (colonnes: id_saison, id_joueur) pour une valeur correcte."
        )
        df["nombre_all_stars_equipe"] = 0
        return df

    all_stars = pd.read_csv(path)  # colonnes attendues: id_saison, id_joueur
    counts = (
        df[df["id_joueur"].isin(all_stars["id_joueur"]) & df.apply(
            lambda r: ((all_stars["id_saison"] == r["id_saison"]) &
                       (all_stars["id_joueur"] == r["id_joueur"])).any(), axis=1)]
        .groupby(["id_saison", "id_club"])["id_joueur"].nunique()
        .reset_index(name="nombre_all_stars_equipe")
    )
    df = df.merge(counts, on=["id_saison", "id_club"], how="left")
    df["nombre_all_stars_equipe"] = df["nombre_all_stars_equipe"].fillna(0).astype(int)
    return df


# --------------------------------------------------------------------------
# PIPELINE PRINCIPAL
# --------------------------------------------------------------------------

def build_dataset() -> pd.DataFrame:
    team_frames, clutch_frames, rank_frames, player_frames, traditional_frames, bio_frames, schedule_frames = \
        [], [], [], [], [], [], []
    player_stats_by_season = {}

    for season in SEASONS:
        try:
            team_frames.append(get_team_advanced_stats(season))
            clutch_frames.append(get_team_clutch_stats(season))
            rank_frames.append(get_conference_rank(season))
            p = get_player_advanced_stats(season)
            player_frames.append(p)
            player_stats_by_season[season] = p
            traditional_frames.append(get_player_traditional_stats(season))
            bio_frames.append(get_player_bio_stats(season))
            schedule_frames.append(get_team_schedule_metrics(season))
        except Exception as e:
            log.error(f"Échec sur la saison {season}: {e}")
            continue

    team_df = pd.concat(team_frames, ignore_index=True)
    clutch_df = pd.concat(clutch_frames, ignore_index=True)
    rank_df = pd.concat(rank_frames, ignore_index=True)
    player_df = pd.concat(player_frames, ignore_index=True)
    traditional_df = pd.concat(traditional_frames, ignore_index=True)
    bio_df = pd.concat(bio_frames, ignore_index=True)
    schedule_df = pd.concat(schedule_frames, ignore_index=True)
    continuity_df = compute_minutes_continuity(player_stats_by_season)

    # Fusion : grain final = joueur x saison x club
    df = player_df.merge(team_df, on=["id_saison", "id_club"], how="left")
    df = df.merge(clutch_df, on=["id_saison", "id_club"], how="left")
    df = df.merge(rank_df, on=["id_saison", "id_club"], how="left")
    df = df.merge(continuity_df, on=["id_saison", "id_club"], how="left")
    df = df.merge(traditional_df, on=["id_saison", "id_club", "id_joueur"], how="left")
    df = df.merge(bio_df, on=["id_saison", "id_club", "id_joueur"], how="left")
    df = df.merge(schedule_df, on=["id_saison", "id_club"], how="left")

    # Libellé lisible pour Power BI
    df["nom_saison"] = df["id_saison"].apply(lambda s: f"Saison {s}")

    # Cible finale
    df["nba_winner"] = df.apply(
        lambda r: "Yes" if NBA_CHAMPIONS.get(r["id_saison"]) == r["nom_club"] else "No",
        axis=1,
    )

    # Proxy blessures tissus mous (seule source utilisée : matchs_manques_saison, via nba_api)
    soft_tissue_df = build_soft_tissue_proxy(df)
    df = df.merge(soft_tissue_df, on=["id_joueur", "id_saison"], how="left")
    df["historique_tissus_mous"] = df["historique_tissus_mous"].fillna(0).astype(int)

    # All-Stars (nécessite fichier externe, sinon 0 partout)
    df = merge_all_star_counts(df)

    # MVP de la saison régulière (flag binaire sur la ligne joueur x saison).
    # NB : en cas de trade en cours de saison, nba_api renvoie plusieurs lignes
    # pour un même joueur (une par club + une ligne "TOT"). Le flag sera donc
    # posé sur TOUTES les lignes du joueur MVP cette saison-là ; filtrez sur
    # la ligne au plus grand minutes_totales si vous voulez une seule ligne.
    df["mvp_saison"] = df.apply(
        lambda r: 1 if NBA_MVP.get(r["id_saison"]) == r["nom_joueur"] else 0,
        axis=1,
    )

    final_cols = [
        "id_saison", "nom_saison", "id_club", "nom_club", "id_joueur", "nom_joueur",
        "offensive_rating", "defensive_rating", "net_rating", "pace",
        "clutch_win_percentage", "conference_rank", "victoires_saison", "defaites_saison",
        "minutes_continuity_percentage",
        "nombre_back_to_back", "nombre_3_matchs_en_4_jours", "distance_voyage_km",
        "nombre_all_stars_equipe",
        "age_saison", "usage_percentage", "minutes_totales", "matchs_manques_saison",
        "taille_cm", "poids_kg",
        "historique_tissus_mous",
        # Box-score traditionnel
        "matchs_joues", "minutes_par_match", "pourcentage_tirs", "pourcentage_3pts",
        "pourcentage_lf", "rebonds_offensifs", "rebonds_defensifs", "rebonds_totaux",
        "passes_decisives", "fautes", "interceptions", "ballons_perdus", "contres", "points",
        "mvp_saison",
        "nba_winner",
    ]
    return df[final_cols]


if __name__ == "__main__":
    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False)
    log.info(f"Terminé -> {OUTPUT_PATH} ({len(dataset)} lignes)")