"""
╔══════════════════════════════════════════════════════════════════╗
║  04_evaluate.py                                                  ║
║                                                                  ║
║  RÔLE : Valider scientifiquement la qualité du modèle.           ║
║                                                                  ║
║  POURQUOI CET ÉTAPE EST INDISPENSABLE ?                          ║
║  Après entraînement, un modèle peut donner de très bons          ║
║  résultats sur les données qu'il a vues (train) mais échouer     ║
║  sur de nouvelles données (test = la réalité).                   ║
║  Ce fichier mesure la performance RÉELLE sur le jeu de test,     ║
║  génère les graphes d'analyse et confirme que le modèle est      ║
║  fiable avant de l'utiliser en production.                       ║
║                                                                  ║
║  CE QU'ON MESURE                                                 ║
║  MAE  (Mean Absolute Error)                                      ║
║       Erreur moyenne en crédits. Si MAE = 15, le modèle se      ║
║       trompe en moyenne de ±15 crédits par prédiction.          ║
║                                                                  ║
║  RMSE (Root Mean Square Error)                                   ║
║       Sensible aux grandes erreurs. Un RMSE >> MAE indique       ║
║       que quelques prédictions sont très mauvaises.              ║
║                                                                  ║
║  MAPE (Mean Absolute Percentage Error)                           ║
║       Erreur relative en %. Plus interprétable pour comparer     ║
║       des groupes de tailles différentes.                        ║
║                                                                  ║
║  ENTRÉE  → output/features.csv                                   ║
║            output/feature_cols.json                              ║
║            output/model_rf_*.pkl                                 ║
║            output/training_results.json                          ║
║                                                                  ║
║  SORTIE  → output/plot_prediction_vs_reel.png                    ║
║            output/plot_importance_features.png                   ║
║            output/plot_residus.png                               ║
║            output/plot_mae_train_vs_test.png                     ║
║            output/evaluation_report.txt                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, json, joblib
import pandas as pd
import numpy  as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Chemins ──────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "output")

N_SEMAINES_TEST = 12

HORIZONS = {
    "7j" : "target_conso_7j",
    "14j": "target_conso_14j",
    "21j": "target_conso_21j",
}

# ── Palette visuelle cohérente ────────────────────────────────────
COULEUR_REEL    = "#1D9E75"   # vert  — valeur réelle
COULEUR_PREDIT  = "#378ADD"   # bleu  — valeur prédite
COULEUR_ECART   = "#E24B4A"   # rouge — zone d'erreur

COULEUR_FAMILLE = {
    "conso"    : "#378ADD",
    "tendance" : "#1D9E75",
    "campagne" : "#EF9F27",
    "budget"   : "#E24B4A",
    "saison"   : "#9F77DD",
}

# ── Utilitaires ───────────────────────────────────────────────────
_log = []

def log(msg=""):
    print(msg)
    _log.append(str(msg))

def title(t):
    log(); log("┌" + "─"*64 + "┐")
    log(f"│  {t:<62}│")
    log("└" + "─"*64 + "┘")

def ok(msg):   log(f"  ✓  {msg}")
def info(msg): log(f"  ·  {msg}")

def enregistrer(fig, nom):
    fig.savefig(os.path.join(OUT, nom), dpi=130, bbox_inches="tight")
    plt.close(fig)
    ok(f"{nom}  →  graphe sauvegardé")

def metriques(y_reel, y_predit):
    mae  = mean_absolute_error(y_reel, y_predit)
    rmse = np.sqrt(mean_squared_error(y_reel, y_predit))
    mask = y_reel > 0
    mape = float(np.abs((y_reel[mask]-y_predit[mask])/y_reel[mask]).mean()*100) \
           if mask.sum() > 0 else float("nan")
    return mae, rmse, mape

# ════════════════════════════════════════════════════════════════
# CHARGEMENT
# ════════════════════════════════════════════════════════════════
title("CHARGEMENT DES MODÈLES ET DES DONNÉES")

for f in ["features.csv","feature_cols.json","training_results.json"]:
    if not os.path.exists(os.path.join(OUT, f)):
        raise FileNotFoundError(
            f"{f} introuvable.\n"
            f"  → Lancez dans l'ordre : 01 → 02 → 03"
        )

df = pd.read_csv(
    os.path.join(OUT, "features.csv"),
    parse_dates=["debut_semaine"]
).sort_values(["groupe_id","debut_semaine"]).reset_index(drop=True)

with open(os.path.join(OUT, "feature_cols.json"))     as f: FEATURES = json.load(f)
with open(os.path.join(OUT, "training_results.json")) as f: res_train = json.load(f)

date_coupure = df["debut_semaine"].max() - pd.Timedelta(weeks=N_SEMAINES_TEST)
df_test      = df[df["debut_semaine"] > date_coupure].copy()
X_test       = np.nan_to_num(df_test[FEATURES].values, nan=0.0)

info(f"Jeu de test : {df_test['debut_semaine'].min().date()}  →  "
     f"{df_test['debut_semaine'].max().date()}  ({len(df_test)} lignes)")

# Charger les modèles et générer les prédictions sur le test
predictions = {}
for h, col in HORIZONS.items():
    mp = os.path.join(OUT, f"model_rf_{h}.pkl")
    if not os.path.exists(mp):
        log(f"  ⚠  model_rf_{h}.pkl introuvable — horizon ignoré")
        continue
    modele = joblib.load(mp)
    y_reel  = np.nan_to_num(df_test[col].values, nan=0.0)
    y_predit = np.maximum(0, modele.predict(X_test))
    mae, rmse, mape = metriques(y_reel, y_predit)
    predictions[h] = {
        "y_reel"  : y_reel,
        "y_predit": y_predit,
        "modele"  : modele,
        "mae" : mae, "rmse": rmse, "mape": mape,
    }
    ok(f"Horizon {h}  →  MAE={mae:.2f} cr  RMSE={rmse:.2f} cr  MAPE={mape:.1f}%")

# ════════════════════════════════════════════════════════════════
# GRAPHE 1  —  Prédiction vs Réel  (3 horizons)
# ════════════════════════════════════════════════════════════════
title("GRAPHE 1  —  PRÉDICTION VS RÉEL")

info("Ce graphe montre si le modèle suit correctement l'évolution réelle.")
info("La zone rouge représente l'écart entre prédit et réel.")

fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=False)
fig.suptitle("Random Forest — Prédiction vs Consommation Réelle\n(jeu de test uniquement)",
             fontsize=13, fontweight="bold", y=1.01)

for ax, (h, col) in zip(axes, HORIZONS.items()):
    if h not in predictions:
        ax.set_visible(False); continue
    p = predictions[h]
    x = range(len(p["y_reel"]))
    ax.plot(x, p["y_reel"],   color=COULEUR_REEL,   lw=2.0, label="Réel (connu)",     zorder=3)
    ax.plot(x, p["y_predit"], color=COULEUR_PREDIT, lw=2.0, label="Prédit (modèle)",
            linestyle="--", zorder=3)
    ax.fill_between(x, p["y_reel"], p["y_predit"],
                    alpha=0.13, color=COULEUR_ECART, label="Écart (erreur)")
    ax.set_title(
        f"Horizon {h}    MAE = {p['mae']:.1f} cr    "
        f"RMSE = {p['rmse']:.1f} cr    MAPE = {p['mape']:.1f}%",
        fontsize=10, pad=6, color="#333333"
    )
    ax.set_ylabel("Crédits consommés", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2, linestyle="--")
    ax.set_facecolor("#f9f9f9")

axes[-1].set_xlabel("Semaine (jeu de test — données non vues à l'entraînement)", fontsize=9)
plt.tight_layout()
enregistrer(fig, "plot_prediction_vs_reel.png")

# ════════════════════════════════════════════════════════════════
# GRAPHE 2  —  Importance des features  (horizon 21j)
# ════════════════════════════════════════════════════════════════
title("GRAPHE 2  —  IMPORTANCE DES FEATURES")

info("Ce graphe révèle quelles variables influencent le plus les prédictions.")
info("Les features les plus importantes guident les futures améliorations du modèle.")

if "21j" in predictions:
    modele_21 = predictions["21j"]["modele"]
    imp = pd.Series(modele_21.feature_importances_, index=FEATURES)
    imp = imp.sort_values(ascending=True)

    # Couleur par famille de feature
    def couleur_famille(nom):
        famille = nom.split("_")[0]
        return COULEUR_FAMILLE.get(famille, "#888780")

    couleurs = [couleur_famille(f) for f in imp.index]
    noms_affichage = [f.replace("_", " ") for f in imp.index]

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(noms_affichage, imp.values, color=couleurs, edgecolor="none", height=0.7)
    ax.set_title("Importance des features — Random Forest (horizon 21j)\n"
                 "Interprétation : plus la valeur est élevée, plus la feature influence la prédiction",
                 fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Importance relative", fontsize=9)
    ax.grid(True, axis="x", alpha=0.2, linestyle="--")
    ax.set_facecolor("#f9f9f9")

    # Légende des familles
    legende = [
        mpatches.Patch(color=c, label=f"{k.upper()} — {desc}")
        for k, c, desc in [
            ("conso",    "#378ADD", "Consommation passée"),
            ("tendance", "#1D9E75", "Tendance récente"),
            ("campagne", "#EF9F27", "Activité campagnes"),
            ("budget",   "#E24B4A", "État quota"),
            ("saison",   "#9F77DD", "Saisonnalité"),
        ]
    ]
    ax.legend(handles=legende, loc="lower right", fontsize=8)
    plt.tight_layout()
    enregistrer(fig, "plot_importance_features.png")

# ════════════════════════════════════════════════════════════════
# GRAPHE 3  —  Analyse des résidus  (horizon 21j)
# ════════════════════════════════════════════════════════════════
title("GRAPHE 3  —  ANALYSE DES RÉSIDUS")

info("Les résidus = réel - prédit.")
info("Un bon modèle a des résidus centrés sur 0, sans pattern visible.")

if "21j" in predictions:
    p       = predictions["21j"]
    résidus = p["y_reel"] - p["y_predit"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Analyse des résidus — horizon 21j\n"
                 "(résidu = valeur réelle − valeur prédite)",
                 fontsize=11, fontweight="bold")

    # Distribution des résidus
    axes[0].hist(résidus, bins=22, color=COULEUR_PREDIT, edgecolor="white", alpha=0.85)
    axes[0].axvline(0,                color=COULEUR_ECART, lw=1.8, linestyle="--",
                    label="Résidu = 0 (prédiction parfaite)")
    axes[0].axvline(résidus.mean(),   color="#888780",     lw=1.2, linestyle=":",
                    label=f"Moyenne des résidus = {résidus.mean():.1f}")
    axes[0].set_title("Distribution des erreurs")
    axes[0].set_xlabel("Erreur (crédits)")
    axes[0].set_ylabel("Fréquence")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.2)
    axes[0].set_facecolor("#f9f9f9")

    # Résidus vs valeurs prédites
    axes[1].scatter(p["y_predit"], résidus,
                    color=COULEUR_PREDIT, alpha=0.5, s=30, edgecolors="none")
    axes[1].axhline(0, color=COULEUR_ECART, lw=1.8, linestyle="--",
                    label="Résidu = 0")
    axes[1].set_title("Résidus vs Valeurs prédites\n"
                       "(nuage horizontal = modèle bien calibré)")
    axes[1].set_xlabel("Valeur prédite (crédits)")
    axes[1].set_ylabel("Résidu")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)
    axes[1].set_facecolor("#f9f9f9")

    plt.tight_layout()
    enregistrer(fig, "plot_residus.png")

# ════════════════════════════════════════════════════════════════
# GRAPHE 4  —  MAE Train vs Test par horizon
# ════════════════════════════════════════════════════════════════
title("GRAPHE 4  —  COMPARAISON TRAIN VS TEST")

info("Ce graphe détecte le surapprentissage (overfitting).")
info("Si MAE test >> MAE train, le modèle a appris par cœur sans généraliser.")

h_list    = list(res_train.keys())
mae_train = [res_train[h]["metriques_train"]["mae"] for h in h_list]
mae_test  = [res_train[h]["metriques_test"]["mae"]  for h in h_list]
x = np.arange(len(h_list))
w = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
b_train = ax.bar(x - w/2, mae_train, w, label="Train", color=COULEUR_PREDIT, alpha=0.85)
b_test  = ax.bar(x + w/2, mae_test,  w, label="Test  (données non vues)", color="#888780", alpha=0.85)

for barre in list(b_train) + list(b_test):
    ax.text(barre.get_x() + barre.get_width()/2,
            barre.get_height() + 0.8,
            f"{barre.get_height():.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_title("Erreur MAE — Train vs Test par horizon\n"
             "(un écart important indique un surapprentissage)",
             fontsize=11, fontweight="bold")
ax.set_xlabel("Horizon de prédiction", fontsize=9)
ax.set_ylabel("MAE (crédits)", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(h_list)
ax.legend(fontsize=9)
ax.grid(True, axis="y", alpha=0.2, linestyle="--")
ax.set_facecolor("#f9f9f9")
plt.tight_layout()
enregistrer(fig, "plot_mae_train_vs_test.png")

# ════════════════════════════════════════════════════════════════
# RAPPORT TEXTE FINAL
# ════════════════════════════════════════════════════════════════
title("RAPPORT FINAL D'ÉVALUATION")

log()
log("  ┌──────────┬──────────────┬──────────────┬──────────────┐")
log("  │ Horizon  │   MAE (cr)   │   RMSE (cr)  │     MAPE     │")
log("  ├──────────┼──────────────┼──────────────┼──────────────┤")
for h in HORIZONS:
    if h in predictions:
        p = predictions[h]
        log(f"  │  {h:<7} │  {p['mae']:>10.2f}  │  {p['rmse']:>10.2f}  │  {p['mape']:>9.1f}%  │")
log("  └──────────┴──────────────┴──────────────┴──────────────┘")
log()
log("  Graphes générés :")
for g in ["plot_prediction_vs_reel.png", "plot_importance_features.png",
          "plot_residus.png", "plot_mae_train_vs_test.png"]:
    log(f"    →  {g}")
with open(os.path.join(OUT, "evaluation_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(_log))
ok("evaluation_report.txt  →  rapport d'évaluation complet")

log()
log("══════════════════════════════════════════════════════════════════")
log("  ÉVALUATION TERMINÉE  —  lancer ensuite : python 05_predict.py")
log("══════════════════════════════════════════════════════════════════")