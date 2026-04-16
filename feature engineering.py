"""
╔══════════════════════════════════════════════════════════════════╗
║  02_feature_engineering.py                                       ║
║                                                                  ║
║  RÔLE : Transformer les données brutes en variables              ║
║         explicatives (features) que le modèle Random Forest      ║
║         peut apprendre. Une ligne = un groupe sur une semaine.   ║
║                                                                  ║
║  ENTRÉE  → output/clean_groupes.json                             ║
║            output/clean_campagnes.json                           ║
║            output/clean_budget_history.json                      ║
║                                                                  ║
║  SORTIE  → output/features.csv         (table d'apprentissage)   ║
║            output/feature_cols.json    (liste des features)      ║
║                                                                  ║
║  STRUCTURE DES FEATURES  (20 variables, 5 familles)              ║
║  ─────────────────────────────────────────────────────────────  ║
║  [CONSO]  Consommation passée      5 variables                   ║
║           Combien le groupe a-t-il consommé sur les             ║
║           1, 2, 3 dernières semaines, et en moyenne             ║
║           sur 4 et 8 semaines ?                                  ║
║                                                                  ║
║  [TENDANCE]  Évolution récente     3 variables                   ║
║           La consommation est-elle en hausse, en baisse,        ║
║           ou stable ? À quelle vitesse évolue-t-elle ?          ║
║                                                                  ║
║  [CAMPAGNE]  Activité récente      4 variables                   ║
║           Combien de campagnes ont été envoyées ? Quel          ║
║           volume moyen de contacts et de coût ?                  ║
║                                                                  ║
║  [BUDGET]  État du quota           4 variables                   ║
║           Quel est le quota total, verrouillé, libre ?          ║
║           Quel ratio du budget est encore disponible ?           ║
║                                                                  ║
║  [SAISON]  Saisonnalité            4 variables                   ║
║           Sommes-nous en période de Ramadan, d'Aïd,            ║
║           de Réveillon ? Quelle était la consommation           ║
║           habituelle cette même semaine les années passées ?     ║
║                                                                  ║
║  TARGETS   Ce que le modèle apprend à prédire                    ║
║           target_conso_7j   : consommation réelle J+7            ║
║           target_conso_14j  : consommation réelle J+14           ║
║           target_conso_21j  : consommation réelle J+21           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, json, warnings
import pandas as pd
import numpy  as np
from datetime import date as Date

# ── Chemins ──────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "output")

# ── Calendrier des événements (chargé depuis 00_events_calendar) ─
# On utilise events_calendar.json produit par 00_events_calendar.py
# au lieu de coder les semaines en dur.
_CAL_PATH = os.path.join(OUT, "events_calendar.json")
if os.path.exists(_CAL_PATH):
    with open(_CAL_PATH, encoding="utf-8") as _f:
        CALENDRIER_EVENTS = json.load(_f)
    # Importer la fonction de lookup
    import sys; sys.path.insert(0, BASE)
    from importlib import import_module
    _cal_mod = import_module("00_events_calendar".replace("-","_")) if False else None
    # Import direct depuis le fichier
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("cal", os.path.join(BASE, "events calendar.py"))
    _cal  = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_cal)
    get_evenement_pour_date = _cal.get_evenement_pour_date
    CALENDRIER_OK = True
else:
    CALENDRIER_OK = False
    CALENDRIER_EVENTS = {}
    # Fallback léger si le calendrier n'a pas encore été généré
    def get_evenement_pour_date(cal, d, groupe_id=None):
        return {"nom":"normal","type":"normal","multiplicateur":1.0,
                "jours_avant":None,"actif":False}

# ── Utilitaires ───────────────────────────────────────────────────
def log(msg=""):   print(msg)
def ok(msg):       log(f"  ✓  {msg}")
def info(msg):     log(f"  ·  {msg}")

def title(t):
    log(); log("┌" + "─"*64 + "┐")
    log(f"│  {t:<62}│")
    log("└" + "─"*64 + "┘")

def charger_clean(nom):
    chemin = os.path.join(OUT, f"clean_{nom}.json")
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"{chemin} introuvable.\n"
            f"  → Lancez d'abord : python 01_load_and_explore.py"
        )
    return pd.read_json(chemin, orient="records")

# ════════════════════════════════════════════════════════════════
# CHARGEMENT
# ════════════════════════════════════════════════════════════════
title("CHARGEMENT DES DONNÉES NETTOYÉES")

df_groupes = charger_clean("groupes")
df_camps   = charger_clean("campagnes")
df_budget  = charger_clean("budget_history")

df_budget["modificationDate"] = pd.to_datetime(df_budget["modificationDate"], utc=True, errors="coerce")
df_camps["dateDebut"]         = pd.to_datetime(df_camps["dateDebut"],         utc=True, errors="coerce")

ok(f"Groupes        : {len(df_groupes)} groupes")
ok(f"Campagnes      : {len(df_camps)} campagnes  "
   f"({df_camps['groupe_id'].nunique()} groupes concernés)")
ok(f"Historique     : {len(df_budget)} opérations budgétaires")

# ════════════════════════════════════════════════════════════════
# ÉTAPE 1  —  SÉRIE TEMPORELLE HEBDOMADAIRE PAR GROUPE
# ════════════════════════════════════════════════════════════════
title("ÉTAPE 1  —  CONSTRUCTION DE LA SÉRIE HEBDOMADAIRE")

# On ne conserve que les lignes de consommation réelle (status=2).
# Les recharges (status=1) ne font pas partie de la consommation.
consommations = df_budget[df_budget["status_id"] == 2].copy()
consommations["montant_absolu"] = consommations["amount"].abs()

# Ramener chaque opération au lundi de sa semaine (normalisation)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    consommations["debut_semaine"] = (
        consommations["modificationDate"]
        .dt.to_period("W")
        .apply(lambda p: p.start_time)
        .dt.tz_localize("UTC")
    )

# Somme de consommation réelle par groupe et par semaine
serie_hebdo = (
    consommations
    .groupby(["groupe_id", "debut_semaine"])
    .agg(consommation_semaine=("montant_absolu", "sum"))
    .reset_index()
)

# Remplir les semaines sans aucune opération avec 0
# (une semaine manquante = aucune campagne envoyée, pas de données perdues)
serie_complete = []
for gid in df_groupes["id"].unique():
    sous_serie = serie_hebdo[serie_hebdo["groupe_id"] == gid]
    if sous_serie.empty:
        continue
    toutes_semaines = pd.DataFrame({
        "debut_semaine": pd.date_range(
            sous_serie["debut_semaine"].min(),
            sous_serie["debut_semaine"].max(),
            freq="W-MON", tz="UTC"
        )
    })
    toutes_semaines["groupe_id"] = gid
    complet = toutes_semaines.merge(sous_serie, on=["groupe_id","debut_semaine"], how="left")
    complet["consommation_semaine"] = complet["consommation_semaine"].fillna(0)
    serie_complete.append(complet)

serie = (
    pd.concat(serie_complete, ignore_index=True)
    .sort_values(["groupe_id","debut_semaine"])
    .reset_index(drop=True)
)
serie["numero_semaine"] = serie["debut_semaine"].dt.isocalendar().week.astype(int)
serie["annee"]          = serie["debut_semaine"].dt.year
serie["mois"]           = serie["debut_semaine"].dt.month

ok(f"Série hebdomadaire construite : {len(serie)} lignes "
   f"({serie['groupe_id'].nunique()} groupes, "
   f"{serie['annee'].min()}–{serie['annee'].max()})")

# ════════════════════════════════════════════════════════════════
# ÉTAPE 2  —  CONSTRUCTION DES FEATURES
# ════════════════════════════════════════════════════════════════
title("ÉTAPE 2  —  CALCUL DES FEATURES PAR GROUPE ET PAR SEMAINE")

lignes = []

for gid in serie["groupe_id"].unique():

    grp_serie = serie[serie["groupe_id"] == gid].reset_index(drop=True)
    grp_info  = df_groupes[df_groupes["id"] == gid].iloc[0]
    n         = len(grp_serie)

    for i in range(n):

        ligne   = grp_serie.iloc[i]
        f       = {}                         # dictionnaire de features

        # ── Métadonnées (non-features, pour identification) ──────
        f["groupe_id"]       = gid
        f["debut_semaine"]   = ligne["debut_semaine"]
        f["numero_semaine"]  = int(ligne["numero_semaine"])
        f["annee"]           = int(ligne["annee"])
        f["mois"]            = int(ligne["mois"])
        # Consommation réelle de CETTE semaine (jamais fournie au modèle —
        # seulement utilisée pour construire les targets)
        f["_conso_reelle"]   = float(ligne["consommation_semaine"])

        # ── Fonction helper : passé récent ───────────────────────
        def passé(n_semaines):
            return grp_serie.iloc[max(0, i-n_semaines):i]["consommation_semaine"]

        # ════════════════════════════════════════════════════════
        # FAMILLE [CONSO]  —  Consommation passée
        # ════════════════════════════════════════════════════════
        # Ces features répondent à la question :
        # "Combien ce groupe a-t-il consommé récemment ?"
        # Le modèle apprend le rythme de consommation habituel.

        f["conso_semaine_1"]      = float(passé(1).sum())   # J-7  (1 semaine)
        f["conso_semaine_2"]      = float(passé(2).sum())   # J-14 (2 semaines)
        f["conso_semaine_3"]      = float(passé(3).sum())   # J-21 (3 semaines)
        f["conso_moyenne_4sem"]   = float(passé(4).mean())  if len(passé(4)) > 0 else 0.0
        f["conso_moyenne_8sem"]   = float(passé(8).mean())  if len(passé(8)) > 0 else 0.0

        # ════════════════════════════════════════════════════════
        # FAMILLE [TENDANCE]  —  Évolution récente
        # ════════════════════════════════════════════════════════
        # Ces features répondent à la question :
        # "La consommation est-elle en train d'augmenter ?"
        # Un groupe dont la consommation monte rapidement sera
        # détecté comme dangereux plus tôt.

        # Volatilité : écart-type sur 4 semaines
        f["tendance_volatilite"]  = float(passé(4).std())  if len(passé(4)) > 1 else 0.0

        # Différence entre les 2 dernières semaines (variation absolue)
        f["tendance_diff_1sem"]   = (
            float(grp_serie.iloc[i-1]["consommation_semaine"] -
                  grp_serie.iloc[i-2]["consommation_semaine"])
            if i >= 2 else 0.0
        )

        # Ratio d'accélération : dernière semaine vs moyenne 4 semaines
        # > 1.0 = consommation au-dessus de la moyenne
        moy_ref = f["conso_moyenne_4sem"] if f["conso_moyenne_4sem"] > 0 else 1.0
        f["tendance_ratio_accel"] = (
            float(grp_serie.iloc[i-1]["consommation_semaine"] / moy_ref)
            if i >= 1 else 1.0
        )

        # ════════════════════════════════════════════════════════
        # FAMILLE [CAMPAGNE]  —  Activité des 21 derniers jours
        # ════════════════════════════════════════════════════════
        # Ces features répondent à la question :
        # "À quelle fréquence et avec quel volume ce groupe envoie ?"
        # Plus le nombre de contacts est élevé, plus le budget consommé l'est.

        d_debut     = ligne["debut_semaine"]
        fenetre_21j = d_debut - pd.Timedelta(days=21)
        fenetre_7j  = d_debut - pd.Timedelta(days=7)

        camps_21j = df_camps[
            (df_camps["groupe_id"] == gid) &
            (df_camps["dateDebut"] >= fenetre_21j) &
            (df_camps["dateDebut"] <  d_debut)
        ]
        camps_7j  = df_camps[
            (df_camps["groupe_id"] == gid) &
            (df_camps["dateDebut"] >= fenetre_7j) &
            (df_camps["dateDebut"] <  d_debut)
        ]

        f["campagne_nb_21j"]              = len(camps_21j)
        f["campagne_nb_7j"]               = len(camps_7j)
        f["campagne_contacts_moy_21j"]    = float(camps_21j["countContact"].mean()) if len(camps_21j) > 0 else 0.0
        f["campagne_cout_moyen_21j"]      = float(camps_21j["budgetUsed"].mean())   if len(camps_21j) > 0 else 0.0

        # ════════════════════════════════════════════════════════
        # FAMILLE [BUDGET]  —  État actuel du quota
        # ════════════════════════════════════════════════════════
        # Ces features répondent à la question :
        # "Où en est le budget du groupe aujourd'hui ?"
        # Le modèle utilise ces valeurs pour calibrer
        # l'urgence de la situation.

        f["budget_quota_total"]    = int(grp_info["quota"])
        f["budget_quota_verrouillee"] = int(grp_info["quotaLoked"])
        f["budget_quota_libre"]    = int(grp_info["quotaFree"])
        f["budget_ratio_libre"]    = (
            f["budget_quota_libre"] / f["budget_quota_total"]
            if f["budget_quota_total"] > 0 else 0.0
        )

        # ════════════════════════════════════════════════════════
        # FAMILLE [SAISON]  —  Saisonnalité et événements
        # ════════════════════════════════════════════════════════
        # Ces features répondent à la question :
        # "Sommes-nous dans une période de forte activité habituelle ?"
        #
        # Le calendrier est calculé dynamiquement via 00_events_calendar.py :
        # - Ramadan / Aïd : dates variables calculées via calendrier hégirien
        # - Réveillon, Rentrée, Fête nationale : dates fixes
        # - Pics récurrents : détectés automatiquement depuis l'historique
        # - Anniversaires : détectés depuis les libellés des campagnes
        # - Événements custom : définis par l'opérateur dans custom_events.json

        date_semaine = ligne["debut_semaine"].date() \
            if hasattr(ligne["debut_semaine"], "date") \
            else Date.fromisoformat(str(ligne["debut_semaine"])[:10])

        evt = get_evenement_pour_date(CALENDRIER_EVENTS, date_semaine, gid)

        f["saison_est_evenement"]      = int(evt["nom"] != "normal")
        f["saison_multiplicateur"]     = float(evt["multiplicateur"])
        f["saison_est_islamique"]      = int(evt["type"] == "islamique")
        f["saison_est_fixe"]           = int(evt["type"] == "fixe")
        f["saison_est_pic_detecte"]    = int(evt["type"] == "pic_detecte")
        f["saison_jours_avant_debut"]  = float(evt["jours_avant"] or 0)

        # Consommation historique de cette même semaine (années précédentes)
        sem = int(ligne["numero_semaine"])
        yr  = int(ligne["annee"])
        meme_semaine_hist = grp_serie[
            (grp_serie["numero_semaine"] == sem) & (grp_serie["annee"] < yr)
        ]["consommation_semaine"]
        f["saison_conso_historique_semaine"] = (
            float(meme_semaine_hist.mean()) if len(meme_semaine_hist) > 0
            else f["conso_moyenne_4sem"]
        )

        # ════════════════════════════════════════════════════════
        # TARGETS  —  Ce que le modèle doit apprendre à prédire
        # ════════════════════════════════════════════════════════
        # La consommation RÉELLE des semaines suivantes.
        # Ces valeurs ne sont disponibles que dans le passé —
        # elles ne seront jamais fournies au modèle en production.

        f["target_conso_7j"]  = float(grp_serie.iloc[i+1]["consommation_semaine"])           if i+1 < n else np.nan
        f["target_conso_14j"] = float(grp_serie.iloc[i+1:i+3]["consommation_semaine"].sum()) if i+2 < n else np.nan
        f["target_conso_21j"] = float(grp_serie.iloc[i+1:i+4]["consommation_semaine"].sum()) if i+3 < n else np.nan

        lignes.append(f)

df_features = pd.DataFrame(lignes)

# ════════════════════════════════════════════════════════════════
# ÉTAPE 3  —  NETTOYAGE FINAL DES FEATURES
# ════════════════════════════════════════════════════════════════
title("ÉTAPE 3  —  NETTOYAGE FINAL")

# Supprimer les lignes sans target (dernières semaines de chaque série)
n_avant = len(df_features)
df_features = df_features.dropna(
    subset=["target_conso_7j","target_conso_14j","target_conso_21j"]
)
info(f"{n_avant - len(df_features)} lignes retirées (fin de série — cible inconnue)")

# Définir les colonnes features (familles [CONSO] à [SAISON])
FEATURE_COLS = [
    c for c in df_features.columns
    if c.startswith(("conso_","tendance_","campagne_","budget_","saison_"))
]

# Remplacer les NaN résiduels dans les features par 0
df_features[FEATURE_COLS] = df_features[FEATURE_COLS].fillna(0).round(4)

ok(f"Features finales : {len(df_features)} lignes  ×  {len(FEATURE_COLS)} variables")

# ════════════════════════════════════════════════════════════════
# ÉTAPE 4  —  SAUVEGARDE
# ════════════════════════════════════════════════════════════════
title("ÉTAPE 4  —  SAUVEGARDE")

df_features.to_csv(os.path.join(OUT, "features.csv"), index=False, encoding="utf-8")
with open(os.path.join(OUT, "feature_cols.json"), "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)

ok("features.csv         →  table d'apprentissage complète")
ok("feature_cols.json    →  liste des 20 features (utilisée par 03 et 05)")

# Résumé structuré par famille
log()
FAMILLES = {
    "[CONSO]    Consommation passée   ": [c for c in FEATURE_COLS if c.startswith("conso_")],
    "[TENDANCE] Évolution récente     ": [c for c in FEATURE_COLS if c.startswith("tendance_")],
    "[CAMPAGNE] Activité campagnes    ": [c for c in FEATURE_COLS if c.startswith("campagne_")],
    "[BUDGET]   État du quota         ": [c for c in FEATURE_COLS if c.startswith("budget_")],
    "[SAISON]   Calendrier événements ": [c for c in FEATURE_COLS if c.startswith("saison_")],
}
log("  Features construites :")
log("  " + "─"*64)
for famille, cols in FAMILLES.items():
    log(f"  {famille} ({len(cols)} var.)")
    for c in cols:
        log(f"     · {c}")
log("  " + "─"*64)
if CALENDRIER_OK:
    log("  Calendrier utilisé : events_calendar.json ✓")
    log("  → Islamique (hijridate), fixes, pics détectés, anniversaires")
else:
    log("  ⚠  Calendrier non trouvé — lancez d'abord 00_events_calendar.py")
log("  " + "─"*64)
log("  Targets à prédire :")
log("     · target_conso_7j   →  consommation des 7 prochains jours")
log("     · target_conso_14j  →  consommation des 14 prochains jours")
log("     · target_conso_21j  →  consommation des 21 prochains jours")

log()
log("══════════════════════════════════════════════════════════════════")
log("  FEATURE ENGINEERING TERMINÉ  —  lancer ensuite : python 03_train_model.py")
log("══════════════════════════════════════════════════════════════════")