"""
╔══════════════════════════════════════════════════════════════════╗
║  05_predict.py                                                   ║
║                                                                  ║
║  RÔLE : Générer les prédictions de quota pour TOUS les groupes   ║
║         actifs (comportement par défaut) ou pour un groupe       ║
║         spécifique si demandé.                                   ║
║                                                                  ║
║  CE QUE CE SCRIPT FAIT POUR CHAQUE GROUPE                        ║
║  1. Récupère l'état actuel du quota (total, verrouillé, libre)   ║
║  2. Charge le vecteur de features de la dernière semaine connue  ║
║  3. Demande au modèle Random Forest : "combien va-t-il           ║
║     consommer dans les H prochains jours ?"                      ║
║  4. Calcule le budget restant prédit                             ║
║  5. Classe le niveau de risque : SAFE / DANGER / CRITIQUE        ║
║  6. Recommande le montant A à ajouter si nécessaire              ║
║  7. Estime le nombre de jours avant épuisement du quota          ║
║                                                                  ║
║  ENTRÉE  → output/clean_groupes.json                             ║
║            output/features.csv                                   ║
║            output/feature_cols.json                              ║
║            output/model_rf_7j.pkl                                ║
║            output/model_rf_14j.pkl                               ║
║            output/model_rf_21j.pkl                               ║
║                                                                  ║
║  SORTIE  → affichage console (tous les groupes ou un seul)       ║
║            output/predictions_tous_groupes.json  (si --save)     ║
║            output/prediction_groupe{id}.json     (si --save)     ║
║                                                                  ║
║  USAGE                                                           ║
║    Tous les groupes, horizon 21j (défaut) :                      ║
║      python 05_predict.py                                        ║
║                                                                  ║
║    Tous les groupes, horizon 7j :                                ║
║      python 05_predict.py --horizon 7                            ║
║                                                                  ║
║    Un seul groupe :                                              ║
║      python 05_predict.py --groupe_id 2 --horizon 14             ║
║                                                                  ║
║    Avec sauvegarde JSON :                                        ║
║      python 05_predict.py --horizon 21 --save                    ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, sys, json, argparse, warnings
import joblib
import numpy  as np
import pandas as pd
warnings.filterwarnings("ignore")

# ── Chemins ──────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "output")

# ── Seuils de classification du risque ───────────────────────────
# Ces valeurs peuvent être ajustées selon la politique de l'organisation.
SEUIL_SAFE     = 0.30   # quota_restant / quota_total > 30%  →  SAFE
SEUIL_CRITIQUE = 0.05   # quota_restant / quota_total ≤ 5%   →  CRITIQUE
                         # entre 5% et 30%                    →  DANGER

# Marge de sécurité ajoutée dans le calcul du montant A recommandé
# Ex : 15% → on conseille d'ajouter 15% de plus que le strict nécessaire.
MARGE_SECURITE = 0.15

# Seuil de variation pour déclarer une "hausse" ou "baisse" de tendance
SEUIL_TENDANCE = 0.20   # variation > 20% de la moyenne → hausse/baisse

# ── Calendrier des événements ─────────────────────────────────────
SEMAINES_RAMADAN   = {2024: list(range(13,17)), 2025: list(range(12,16))}
SEMAINES_AID       = {2024: [16,17,25,26],      2025: [15,16,14,15]}
SEMAINES_REVEILLON = [51, 52, 1]

# ── Icônes d'affichage ────────────────────────────────────────────
ICONE_RISQUE   = {"SAFE": "✅  SAFE", "DANGER": "⚠️   DANGER", "CRITIQUE": "🔴  CRITIQUE"}
ICONE_TENDANCE = {"hausse": "↗  hausse", "stable": "→  stable", "baisse": "↘  baisse"}

# ── Cache mémoire (évite de recharger les fichiers à chaque appel) ─
_cache = {}

# ════════════════════════════════════════════════════════════════
# CHARGEMENT DES RESSOURCES
# ════════════════════════════════════════════════════════════════

def charger_ressources():
    """Charge les modèles, features et groupes en mémoire une seule fois."""
    if _cache:
        return _cache

    fichiers_requis = {
        "features.csv"         : "02_feature_engineering.py",
        "feature_cols.json"    : "02_feature_engineering.py",
        "clean_groupes.json"   : "01_load_and_explore.py",
    }
    for fichier, script in fichiers_requis.items():
        chemin = os.path.join(OUT, fichier)
        if not os.path.exists(chemin):
            raise FileNotFoundError(
                f"{fichier} introuvable.\n"
                f"  → Lancez d'abord : python {script}"
            )

    _cache["df_features"] = pd.read_csv(
        os.path.join(OUT, "features.csv"),
        parse_dates=["debut_semaine"]
    )
    _cache["feature_cols"] = json.load(open(os.path.join(OUT, "feature_cols.json")))
    _cache["df_groupes"]   = pd.read_json(
        os.path.join(OUT, "clean_groupes.json"), orient="records"
    )

    # Chargement des 3 modèles (7j, 14j, 21j)
    modeles = {}
    for h in ["7j", "14j", "21j"]:
        chemin_model = os.path.join(OUT, f"model_rf_{h}.pkl")
        if os.path.exists(chemin_model):
            modeles[h] = joblib.load(chemin_model)

    if not modeles:
        raise FileNotFoundError(
            "Aucun modèle trouvé dans output/.\n"
            "  → Lancez d'abord : python 03_train_model.py"
        )
    _cache["modeles"] = modeles
    return _cache

# ════════════════════════════════════════════════════════════════
# FONCTIONS DE CALCUL
# ════════════════════════════════════════════════════════════════

def obtenir_vecteur_features(df_features, feature_cols, groupe_id):
    """
    Récupère le dernier vecteur de features connu pour ce groupe.
    C'est le point de départ de la prédiction.
    """
    données_groupe = df_features[df_features["groupe_id"] == groupe_id]
    données_groupe = données_groupe.sort_values("debut_semaine")

    if données_groupe.empty:
        raise ValueError(
            f"Aucune donnée historique pour groupe_id={groupe_id}.\n"
            f"  Vérifiez que ce groupe existe dans les données."
        )
    dernière_ligne = données_groupe.iloc[-1]
    X = dernière_ligne[feature_cols].fillna(0).values.reshape(1, -1)
    return X, dernière_ligne

def classifier_risque(budget_restant, quota_total):
    """
    Classifie le niveau de risque selon le ratio budget restant / quota total.
    SAFE     : ratio > 30%
    DANGER   : 5% < ratio ≤ 30%
    CRITIQUE : ratio ≤ 5% ou budget déjà épuisé
    """
    if quota_total <= 0 or budget_restant <= 0:
        return "CRITIQUE"
    ratio = budget_restant / quota_total
    if ratio <= SEUIL_CRITIQUE:
        return "CRITIQUE"
    if ratio <= SEUIL_SAFE:
        return "DANGER"
    return "SAFE"

def calculer_montant_A(conso_prevue, quota_free, quota_total):
    """
    Calcule le montant recommandé à ajouter au groupe.

    Formule :
      A = max(0, consommation_prévue − quota_libre + marge_sécurité)

    La marge de sécurité évite que le groupe retombe à 0 immédiatement
    après la recharge.
    """
    marge = quota_total * MARGE_SECURITE
    A     = max(0.0, conso_prevue - quota_free + marge)
    return round(A, 2), round(marge, 2)

def calculer_tendance(dernière_ligne, conso_moyenne_4sem):
    """
    Évalue si la consommation récente est en hausse, stable ou baisse
    en comparant la variation absolue à la moyenne de référence.
    """
    diff   = float(dernière_ligne.get("tendance_diff_1sem", 0))
    seuil  = conso_moyenne_4sem * SEUIL_TENDANCE if conso_moyenne_4sem > 0 else 1.0
    if diff > seuil:
        return "hausse", round(diff, 2)
    if diff < -seuil:
        return "baisse", round(diff, 2)
    return "stable", round(diff, 2)

def détecter_événements(date_début, horizon_jours):
    """
    Vérifie si un événement saisonnier (Ramadan, Aïd, Réveillon)
    tombe dans la fenêtre de l'horizon demandé.
    """
    événements = []
    for d in pd.date_range(date_début, periods=horizon_jours, freq="D"):
        iso = d.isocalendar()
        yr, sem = int(iso[0]), int(iso[1])
        if sem in SEMAINES_RAMADAN.get(yr, []):   événements.append("Ramadan")
        if sem in SEMAINES_AID.get(yr, []):        événements.append("Aïd")
        if sem in SEMAINES_REVEILLON:              événements.append("Réveillon")
    résultat = list(dict.fromkeys(événements))   # dédoublonner sans changer l'ordre
    return résultat if résultat else ["Aucun"]

def estimer_jours_avant_zero(quota_libre, conso_moyenne_4sem, conso_prevue, horizon):
    """
    Donne deux estimations complémentaires du temps avant épuisement :
    - Estimation historique : basée sur le rythme moyen des 4 dernières semaines
    - Estimation prédite   : basée sur la consommation prévue par le modèle
    """
    conso_journalière = (conso_moyenne_4sem / 7.0) if conso_moyenne_4sem > 0 else 0.001
    jours_historique  = round(quota_libre / conso_journalière, 1)

    if conso_prevue > 0:
        jours_predit = round((quota_libre / conso_prevue) * horizon, 1)
    else:
        jours_predit = float("inf")

    return jours_historique, jours_predit

# ════════════════════════════════════════════════════════════════
# FONCTION PRINCIPALE DE PRÉDICTION
# ════════════════════════════════════════════════════════════════

def predire(groupe_id: int, horizon: int, verbose: bool = True) -> dict:
    """
    Prédit la consommation future et génère le résultat métier complet
    pour un groupe donné.

    Paramètres
    ──────────
    groupe_id  :  identifiant du groupe (colonne 'id' dans la table Groupe)
    horizon    :  7, 14 ou 21 (jours)
    verbose    :  True pour afficher le rapport formaté en console

    Retour
    ──────
    dict contenant tous les indicateurs métier
    """

    # ── Validation ────────────────────────────────────────────
    correspondance_horizon = {7: "7j", 14: "14j", 21: "21j"}
    if horizon not in correspondance_horizon:
        raise ValueError(
            f"Horizon invalide : {horizon}.\n"
            f"  Valeurs acceptées : 7, 14 ou 21 (jours)"
        )
    clé_horizon = correspondance_horizon[horizon]

    # ── Ressources ────────────────────────────────────────────
    res         = charger_ressources()
    df_features = res["df_features"]
    feature_cols = res["feature_cols"]
    df_groupes  = res["df_groupes"]
    modeles     = res["modeles"]

    if clé_horizon not in modeles:
        raise ValueError(
            f"Le modèle pour l'horizon {clé_horizon} est absent.\n"
            f"  → Relancez : python 03_train_model.py"
        )

    # ── Données du groupe ─────────────────────────────────────
    lignes = df_groupes[df_groupes["id"] == groupe_id]
    if lignes.empty:
        raise ValueError(f"groupe_id={groupe_id} introuvable.")

    g            = lignes.iloc[0]
    nom_groupe   = str(g["name"])
    quota_total  = int(g["quota"])
    quota_verrou = int(g.get("quotaLoked", 0))
    quota_libre  = int(g.get("quotaFree", quota_total - quota_verrou))

    # Vérification de cohérence (sécurité)
    quota_libre = quota_total - quota_verrou   # recalcul défensif

    # ── Vecteur d'entrée du modèle ────────────────────────────
    X, dernière_ligne = obtenir_vecteur_features(df_features, feature_cols, groupe_id)

    # ── Prédiction ────────────────────────────────────────────
    conso_prevue = round(max(0.0, float(modeles[clé_horizon].predict(X)[0])), 2)

    # ── Calculs métier ────────────────────────────────────────
    budget_restant  = round(quota_libre - conso_prevue, 2)
    niveau_risque   = classifier_risque(budget_restant, quota_total)
    montant_A, marge = calculer_montant_A(conso_prevue, quota_libre, quota_total)

    conso_moy_4sem  = float(dernière_ligne.get("conso_moyenne_4sem", conso_prevue/horizon*7))
    jours_hist, jours_pred = estimer_jours_avant_zero(
        quota_libre, conso_moy_4sem, conso_prevue, horizon
    )

    quota_épuisé    = budget_restant <= 0
    tendance_label, tendance_val = calculer_tendance(dernière_ligne, conso_moy_4sem)
    événements      = détecter_événements(pd.Timestamp.now(), horizon)

    # ── Résultat structuré ────────────────────────────────────
    résultat = {
        # Identification
        "groupe_id"                 : groupe_id,
        "groupe_nom"                : nom_groupe,
        "horizon_jours"             : horizon,

        # État actuel du quota (avant prédiction)
        "quota_total"               : quota_total,
        "quota_verrouille"          : quota_verrou,
        "quota_libre"               : quota_libre,

        # Résultat de la prédiction
        "consommation_prevue_credits": conso_prevue,
        "budget_restant_predit"      : budget_restant,

        # Sortie métier principale
        "niveau_risque"              : niveau_risque,
        "montant_A_a_ajouter"        : montant_A,
        "marge_securite_incluse"     : marge,

        # Indicateurs temporels
        "quota_atteint_zero"         : quota_épuisé,
        "jours_avant_zero_historique": jours_hist,
        "jours_avant_zero_predit"    : jours_pred,
        "semaines_avant_zero"        : round(jours_hist / 7, 1),

        # Contexte
        "tendance"                   : tendance_label,
        "tendance_variation"         : tendance_val,
        "evenements_dans_horizon"    : événements,
    }

    # ── Affichage rapport console ─────────────────────────────
    if verbose:
        print()
        print("╔" + "═"*56 + "╗")
        print(f"║  PRÉDICTION QUOTA  —  {nom_groupe.upper():<33}║")
        print("╠" + "═"*56 + "╣")
        print(f"║  Groupe ID                 : {groupe_id:<26}║")
        print(f"║  Horizon de prédiction     : {horizon} jours{'':<22}║")
        print("╠" + "═"*56 + "╣")
        print(f"║  ÉTAT ACTUEL DU QUOTA{'':<35}║")
        print(f"║  ──────────────────────────────────────────────────  ║")
        print(f"║  quota_total               : {quota_total:>10} crédits{'':<12}║")
        print(f"║  quota_verrouillé          : {quota_verrou:>10} crédits  (campagnes en cours)║")
        print(f"║  quota_libre               : {quota_libre:>10} crédits  (disponible)    ║")
        print("╠" + "═"*56 + "╣")
        print(f"║  PRÉDICTION  (Random Forest){'':<28}║")
        print(f"║  ──────────────────────────────────────────────────  ║")
        print(f"║  Consommation prévue        : {conso_prevue:>8.1f} crédits{'':<14}║")
        print(f"║  Budget restant prédit      : {budget_restant:>8.1f} crédits{'':<14}║")
        print("╠" + "═"*56 + "╣")
        print(f"║  RÉSULTAT MÉTIER{'':<40}║")
        print(f"║  ──────────────────────────────────────────────────  ║")
        print(f"║  Niveau de risque           :  {ICONE_RISQUE[niveau_risque]:<25}║")
        print(f"║  Montant A à ajouter        : {montant_A:>8.1f} crédits{'':<14}║")
        print(f"║  (marge sécurité incluse    : {marge:>8.1f} crédits){'':<12}║")
        print("╠" + "═"*56 + "╣")
        print(f"║  INDICATEURS TEMPORELS{'':<34}║")
        print(f"║  ──────────────────────────────────────────────────  ║")
        if quota_épuisé:
            print(f"║  ⚠  Quota déjà épuisé — recharge urgente requise{'':<5}║")
        else:
            print(f"║  Jours avant quota 0 (hist.) : ~{jours_hist:<5.0f} jours{'':<17}║")
            print(f"║  Jours avant quota 0 (prédit): ~{jours_pred:<5.0f} jours{'':<17}║")
            print(f"║  Semaines avant quota 0      : ~{jours_hist/7:<5.1f} semaines{'':<14}║")
        print("╠" + "═"*56 + "╣")
        print(f"║  CONTEXTE{'':<47}║")
        print(f"║  ──────────────────────────────────────────────────  ║")
        print(f"║  Tendance récente           :  {ICONE_TENDANCE[tendance_label]:<25}║")
        print(f"║  Événements dans l'horizon  :  {', '.join(événements):<25}║")
        print("╚" + "═"*56 + "╝")
        print()

    return résultat

# ════════════════════════════════════════════════════════════════
# TABLEAU DE SYNTHÈSE — tous les groupes
# ════════════════════════════════════════════════════════════════

def afficher_synthese(liste_résultats):
    """Affiche un tableau récapitulatif pour tous les groupes."""
    ICONE = {"SAFE":"✅","DANGER":"⚠️ ","CRITIQUE":"🔴"}

    print()
    print("╔" + "═"*74 + "╗")
    print(f"║  {'SYNTHÈSE — TOUS LES GROUPES':<72}║")
    print("╠" + "═"*22 + "╦" + "═"*12 + "╦" + "═"*15 + "╦" + "═"*15 + "╦" + "═"*7 + "╣")
    print(f"║  {'Groupe':<20}  ║ {'Risque':<10} ║ {'Conso prévue':>13} ║ {'Montant A':>13} ║ {'J→0':>5} ║")
    print("╠" + "═"*22 + "╬" + "═"*12 + "╬" + "═"*15 + "╬" + "═"*15 + "╬" + "═"*7 + "╣")
    for r in liste_résultats:
        ic  = ICONE.get(r["niveau_risque"], "")
        j0  = f"~{r['jours_avant_zero_historique']:.0f}"
        print(f"║  {r['groupe_nom']:<20}  ║ {ic} {r['niveau_risque']:<8} "
              f"║ {r['consommation_prevue_credits']:>11.1f} cr "
              f"║ {r['montant_A_a_ajouter']:>11.1f} cr "
              f"║ {j0:>5} ║")
    print("╚" + "═"*22 + "╩" + "═"*12 + "╩" + "═"*15 + "╩" + "═"*15 + "╩" + "═"*7 + "╝")
    print()

# ════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE CLI
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prédiction quota EasyBulk — Random Forest",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--groupe_id", type=int, default=None,
        help="Prédire pour un seul groupe (ex: --groupe_id 2)\n"
             "Si non précisé : prédit pour TOUS les groupes actifs."
    )
    parser.add_argument(
        "--horizon", type=int, default=21, choices=[7, 14, 21],
        help="Horizon de prédiction en jours (défaut : 21)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Sauvegarder les résultats en JSON dans output/"
    )
    args = parser.parse_args()

    res = charger_ressources()

    if args.groupe_id is not None:
        # ── Mode : un seul groupe ────────────────────────────
        résultat = predire(args.groupe_id, args.horizon, verbose=True)

        if args.save:
            nom_fichier = f"prediction_groupe{args.groupe_id}_{args.horizon}j.json"
            with open(os.path.join(OUT, nom_fichier), "w", encoding="utf-8") as f:
                json.dump(résultat, f, indent=2, ensure_ascii=False)
            print(f"  ✓  Résultat sauvegardé  →  {nom_fichier}")

    else:
        # ── Mode par défaut : TOUS les groupes actifs ────────
        df_groupes = res["df_groupes"]

        # Filtrer sur les groupes actifs uniquement
        if "est_actif" in df_groupes.columns:
            groupes_actifs = df_groupes[df_groupes["est_actif"] == 1]
        else:
            groupes_actifs = df_groupes

        ids_groupes = groupes_actifs["id"].tolist()

        print(f"\n  Prédiction pour {len(ids_groupes)} groupe(s) actif(s) "
              f"— horizon {args.horizon}j\n")

        tous_résultats = []
        for gid in ids_groupes:
            try:
                r = predire(gid, args.horizon, verbose=True)
                tous_résultats.append(r)
            except Exception as e:
                print(f"  ⚠  Groupe {gid} — erreur : {e}\n")

        # Tableau de synthèse final
        if tous_résultats:
            afficher_synthese(tous_résultats)

        if args.save and tous_résultats:
            nom_fichier = f"predictions_tous_groupes_{args.horizon}j.json"
            with open(os.path.join(OUT, nom_fichier), "w", encoding="utf-8") as f:
                json.dump(tous_résultats, f, indent=2, ensure_ascii=False)
            print(f"  ✓  Résultats sauvegardés  →  {nom_fichier}")