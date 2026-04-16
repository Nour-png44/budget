"""
╔══════════════════════════════════════════════════════════════════╗
║  00_events_calendar.py                                           ║
║                                                                  ║
║  RÔLE : Construire le calendrier complet des événements qui      ║
║         influencent la consommation de messages d'un groupe.     ║
║                                                                  ║
║  POURQUOI CE MODULE EXISTE ?                                     ║
║  La consommation de messages n'est pas uniforme tout au long     ║
║  de l'année. Trois types d'événements créent des pics :          ║
║                                                                  ║
║  1. CALENDRIER ISLAMIQUE  (dates variables chaque année)         ║
║     Ramadan, Aïd el-Fitr, Aïd el-Adha                           ║
║     Ces fêtes se décalent de ~11 jours par an.                   ║
║     → Calculé automatiquement via la bibliothèque hijridate      ║
║                                                                  ║
║  2. PICS RÉCURRENTS DÉTECTÉS  (depuis l'historique)              ║
║     Certaines semaines de l'année montrent systématiquement      ║
║     une consommation plus élevée que la moyenne.                 ║
║     Ex : fin d'année fiscale, rentrée, été…                     ║
║     → Détectés automatiquement par analyse de budget_history     ║
║                                                                  ║
║  3. ANNIVERSAIRES FIXES  (même date chaque année)                ║
║     Ex : Orange fête son anniversaire le 12 mars chaque année   ║
║     et envoie une campagne massive à ses clients.                ║
║     → Détectés depuis les titres des campagnes ou              ║
║       depuis des dates récurrentes dans l'historique             ║
║                                                                  ║
║  COMPATIBILITÉ                                                   ║
║  Ce module ne dépend d'aucun secteur spécifique.                 ║
║  Il fonctionne pour n'importe quelle société cliente             ║
║  (banque, opérateur télécom, administration, retail…)           ║
║                                                                  ║
║  ENTRÉE  → output/clean_budget_history.json                      ║
║            output/clean_campagnes.json                           ║
║            (optionnel) data/custom_events.json                   ║
║                                                                  ║
║  SORTIE  → output/events_calendar.json                           ║
║            output/events_report.txt                              ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, json, warnings
import pandas as pd
import numpy  as np
from datetime     import date, timedelta
from collections  import defaultdict

# ── Chemins ──────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "output")
DATA = os.path.join(BASE, "data")

# ── Paramètres de détection ───────────────────────────────────────
# Un pic est détecté si la consommation dépasse ce multiple de la moyenne
SEUIL_PIC_RECURRENT   = 1.5    # x1.5 la moyenne globale → pic détecté
# Un anniversaire est confirmé s'il apparaît au moins N années
MIN_ANNEES_ANNIVERSAIRE = 2
# Fenêtre autour d'un événement (avant + après en jours)
FENETRE_AVANT_EVENEMENT = 3    # 3 jours avant = préparation
FENETRE_APRES_EVENEMENT = 2    # 2 jours après = suite
# Seuil de multiplicateur de consommation pour qualifier un événement
SEUIL_MULTIPLICATEUR_FORT  = 2.0   # événement majeur (Aïd, Ramadan)
SEUIL_MULTIPLICATEUR_MOYEN = 1.5   # événement modéré (réveillon, anniversaire)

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
def warn(msg): log(f"  ⚠  {msg}")

# ════════════════════════════════════════════════════════════════
# MODULE 1  —  CALENDRIER ISLAMIQUE
# ════════════════════════════════════════════════════════════════

def calculer_calendrier_islamique(annee_debut: int, annee_fin: int) -> list:
    """
    Calcule les dates exactes des fêtes islamiques pour chaque année.

    Les fêtes islamiques suivent le calendrier hégirien (lunaire) et
    se décalent de ~11 jours vers l'avant chaque année solaire.
    On ne peut pas les coder en dur — elles doivent être calculées.

    Correspondances Hijri → Grégorien :
      Ramadan        = mois 9  (29 ou 30 jours selon la lune)
      Aïd el-Fitr    = 1er Chawwal  (fin du Ramadan)
      Aïd el-Adha    = 10 Dhou al-Hijja
    """
    try:
        from hijridate import Hijri
    except ImportError:
        warn("hijridate non installé — pip install hijridate==2.3.0")
        warn("Calendrier islamique désactivé — utilisation des semaines approximatives")
        return _calendrier_islamique_approx(annee_debut, annee_fin)

    événements = []

    # On itère sur les années hégiriennes correspondantes
    # 2023 grégorien ≈ 1444-1445 H, on couvre large
    for annee_h in range(1444, 1448):
        try:
            # ── Ramadan (mois 9) ─────────────────────────────────
            debut_ramadan = Hijri(annee_h, 9, 1).to_gregorian()
            # Le Ramadan dure 29 ou 30 jours selon la lune
            # On essaie le 30, sinon le 29
            try:
                fin_ramadan = Hijri(annee_h, 9, 30).to_gregorian()
            except:
                fin_ramadan = Hijri(annee_h, 9, 29).to_gregorian()

            an_g = debut_ramadan.year
            if annee_debut <= an_g <= annee_fin:
                événements.append({
                    "nom"          : "Ramadan",
                    "type"         : "islamique",
                    "annee"        : an_g,
                    "date_debut"   : str(debut_ramadan),
                    "date_fin"     : str(fin_ramadan),
                    "duree_jours"  : (fin_ramadan - debut_ramadan).days + 1,
                    "multiplicateur": 1.8,   # +80% conso habituel
                    "description"  : "Mois sacré — pic d'envoi de notifications religieuses",
                })

            # ── Aïd el-Fitr (1er Chawwal = mois 10) ─────────────
            eid_fitr = Hijri(annee_h, 10, 1).to_gregorian()
            an_g = eid_fitr.year
            if annee_debut <= an_g <= annee_fin:
                événements.append({
                    "nom"          : "Aïd el-Fitr",
                    "type"         : "islamique",
                    "annee"        : an_g,
                    "date_debut"   : str(eid_fitr - timedelta(days=1)),
                    "date_fin"     : str(eid_fitr + timedelta(days=2)),
                    "duree_jours"  : 4,
                    "multiplicateur": 2.2,
                    "description"  : "Fête de la rupture du jeûne — pic majeur de SMS",
                })

            # ── Aïd el-Adha (10 Dhou al-Hijja = mois 12) ────────
            eid_adha = Hijri(annee_h, 12, 10).to_gregorian()
            an_g = eid_adha.year
            if annee_debut <= an_g <= annee_fin:
                événements.append({
                    "nom"          : "Aïd el-Adha",
                    "type"         : "islamique",
                    "annee"        : an_g,
                    "date_debut"   : str(eid_adha - timedelta(days=1)),
                    "date_fin"     : str(eid_adha + timedelta(days=2)),
                    "duree_jours"  : 4,
                    "multiplicateur": 2.0,
                    "description"  : "Fête du sacrifice — pic majeur de SMS",
                })

        except Exception as e:
            warn(f"Erreur calendrier islamique année H={annee_h} : {e}")
            continue

    return événements


def _calendrier_islamique_approx(annee_debut, annee_fin):
    """Fallback si hijridate n'est pas disponible — semaines ISO approximatives."""
    APPROX = {
        2023: [("Ramadan",  "2023-03-23","2023-04-20"),
               ("Aïd el-Fitr", "2023-04-21","2023-04-23"),
               ("Aïd el-Adha", "2023-06-27","2023-06-29")],
        2024: [("Ramadan",  "2024-03-11","2024-04-09"),
               ("Aïd el-Fitr", "2024-04-10","2024-04-12"),
               ("Aïd el-Adha", "2024-06-16","2024-06-18")],
        2025: [("Ramadan",  "2025-03-01","2025-03-29"),
               ("Aïd el-Fitr", "2025-03-30","2025-04-01"),
               ("Aïd el-Adha", "2025-06-06","2025-06-08")],
    }
    résultat = []
    for an, fêtes in APPROX.items():
        if annee_debut <= an <= annee_fin:
            for nom, début, fin in fêtes:
                résultat.append({
                    "nom": nom, "type": "islamique", "annee": an,
                    "date_debut": début, "date_fin": fin,
                    "duree_jours": (pd.Timestamp(fin)-pd.Timestamp(début)).days+1,
                    "multiplicateur": 2.0, "description": "Approximatif (hijridate absent)",
                })
    return résultat


# ════════════════════════════════════════════════════════════════
# MODULE 2  —  ÉVÉNEMENTS FIXES (Réveillon, etc.)
# ════════════════════════════════════════════════════════════════

def calendrier_evenements_fixes(annee_debut: int, annee_fin: int) -> list:
    """
    Événements à date fixe dans le calendrier grégorien.
    Ces événements se répètent exactement chaque année.
    """
    événements = []
    for an in range(annee_debut, annee_fin + 1):
        événements += [
            {
                "nom"          : "Réveillon / Nouvel An",
                "type"         : "fixe_gregorien",
                "annee"        : an,
                "date_debut"   : f"{an}-12-24",
                "date_fin"     : f"{an+1}-01-02",
                "duree_jours"  : 10,
                "multiplicateur": 1.5,
                "description"  : "Fêtes de fin d'année — pic de SMS vœux",
            },
            {
                "nom"          : "Rentrée scolaire",
                "type"         : "fixe_gregorien",
                "annee"        : an,
                "date_debut"   : f"{an}-09-01",
                "date_fin"     : f"{an}-09-07",
                "duree_jours"  : 7,
                "multiplicateur": 1.3,
                "description"  : "Rentrée — pic campagnes promotionnelles",
            },
            {
                "nom"          : "Fête nationale tunisienne",
                "type"         : "fixe_gregorien",
                "annee"        : an,
                "date_debut"   : f"{an}-03-20",
                "date_fin"     : f"{an}-03-21",
                "duree_jours"  : 2,
                "multiplicateur": 1.4,
                "description"  : "Fête de l'indépendance",
            },
        ]
    return événements


# ════════════════════════════════════════════════════════════════
# MODULE 3  —  DÉTECTION AUTOMATIQUE PICS RÉCURRENTS
# ════════════════════════════════════════════════════════════════

def detecter_pics_recurrents(df_budget: pd.DataFrame,
                              groupe_id: int = None) -> list:
    """
    Analyse l'historique de consommation et détecte automatiquement
    les semaines ISO qui présentent systématiquement un pic.

    Méthode :
      1. Calculer la consommation moyenne par (semaine_iso, annee)
      2. Calculer la moyenne globale de référence
      3. Si une semaine dépasse 1.5× la moyenne sur ≥ 2 années → pic confirmé
      4. Retourner les semaines confirmées avec leur multiplicateur observé

    Ce mécanisme fonctionne pour n'importe quelle société :
    - Opérateur télécom → pic autour de la fête nationale
    - Banque → pic fin de trimestre (virements, relevés)
    - Retailer → pic Soldes, Black Friday
    """
    conso = df_budget[df_budget["status_id"] == 2].copy()
    if groupe_id:
        conso = conso[conso["groupe_id"] == groupe_id]

    if conso.empty:
        return []

    conso["modificationDate"] = pd.to_datetime(conso["modificationDate"], errors="coerce")
    conso["montant_abs"]      = conso["amount"].abs()
    conso["semaine"]          = conso["modificationDate"].dt.isocalendar().week.astype(int)
    conso["annee"]            = conso["modificationDate"].dt.year

    # Consommation par (groupe, semaine, année)
    par_semaine = (
        conso.groupby(["groupe_id","semaine","annee"])
        ["montant_abs"].sum().reset_index()
    )

    # Moyenne globale de référence (toutes semaines normales)
    moy_globale = par_semaine["montant_abs"].median()
    if moy_globale == 0:
        return []

    # Pour chaque semaine : combien d'années ont montré un pic ?
    semaines_pic = []
    for sem in range(1, 53):
        sub = par_semaine[par_semaine["semaine"] == sem]
        if sub.empty:
            continue
        annees_pic = sub[sub["montant_abs"] > moy_globale * SEUIL_PIC_RECURRENT]["annee"].tolist()
        if len(annees_pic) >= MIN_ANNEES_ANNIVERSAIRE:
            mult_moyen = round(
                sub.loc[sub["annee"].isin(annees_pic), "montant_abs"].mean() / moy_globale,
                2
            )
            semaines_pic.append({
                "semaine_iso"    : sem,
                "annees_detectees": annees_pic,
                "multiplicateur" : mult_moyen,
                "fiabilite"      : len(annees_pic),
            })

    return semaines_pic


# ════════════════════════════════════════════════════════════════
# MODULE 4  —  DÉTECTION ANNIVERSAIRES DEPUIS LES CAMPAGNES
# ════════════════════════════════════════════════════════════════

def detecter_anniversaires(df_campagnes: pd.DataFrame) -> list:
    """
    Analyse les titres et dates des campagnes pour détecter
    des événements récurrents annuels (anniversaires, promotions fixes…)

    Méthode :
      1. Grouper les campagnes par (mois, jour) et groupe
      2. Si la même combinaison (mois-jour) apparaît dans ≥ 2 années
         avec un volume de contacts > moyenne → anniversaire détecté
      3. Analyser les mots-clés dans les libellés pour nommer l'événement

    Exemples détectés :
      - "Orange fête ses 15 ans" → chaque 12 mars
      - "Promotion Ramadan"     → détecté via libellé
      - "Soldes été"            → 1er juillet chaque année
    """
    if df_campagnes.empty:
        return []

    df = df_campagnes.copy()
    df["dateDebut"] = pd.to_datetime(df["dateDebut"], utc=True, errors="coerce")
    df = df.dropna(subset=["dateDebut"])
    df["mois"] = df["dateDebut"].dt.month
    df["jour"] = df["dateDebut"].dt.day
    df["annee"] = df["dateDebut"].dt.year

    moy_contacts = df["countContact"].median()
    anniversaires = []

    for gid in df["groupe_id"].unique():
        sous = df[df["groupe_id"] == gid]

        # Grouper par (mois, jour)
        par_date = (
            sous.groupby(["mois","jour","annee"])
            .agg(
                nb_camps   =("id",           "count"),
                tot_contact=("countContact", "sum"),
                libelles   =("libelle",      lambda x: " | ".join(x.dropna().unique()[:3]))
            )
            .reset_index()
        )

        # Trouver les (mois, jour) qui reviennent ≥ 2 années avec volume élevé
        for (mois, jour), grp in par_date.groupby(["mois","jour"]):
            if len(grp) < MIN_ANNEES_ANNIVERSAIRE:
                continue
            if grp["tot_contact"].mean() < moy_contacts * 1.2:
                continue

            # Extraire un nom depuis les libellés
            tous_libelles = " ".join(grp["libelles"].tolist()).lower()
            nom_evt = _extraire_nom_evenement(tous_libelles, mois, jour)

            anniversaires.append({
                "groupe_id"      : int(gid),
                "mois"           : int(mois),
                "jour"           : int(jour),
                "label_detecte"  : f"{jour:02d}/{mois:02d}",
                "nom_evenement"  : nom_evt,
                "annees"         : sorted(grp["annee"].tolist()),
                "contacts_moyen" : round(grp["tot_contact"].mean()),
                "multiplicateur" : round(grp["tot_contact"].mean() / moy_contacts, 2),
                "description"    : f"Anniversaire/événement récurrent détecté depuis libellés campagnes",
            })

    return anniversaires


def _extraire_nom_evenement(texte: str, mois: int, jour: int) -> str:
    """
    Tente d'identifier le nom de l'événement depuis le texte des libellés.
    Fonctionne en arabe, français et anglais.
    """
    MOTS_CLES = {
        "anniversaire"  : ["anniversaire","anniv","birthday","ذكرى","عيد ميلاد"],
        "ramadan"       : ["ramadan","رمضان"],
        "eid"           : ["eid","عيد","aid","aïd"],
        "solde"         : ["solde","promo","promotion","offre","réduction"],
        "noel"          : ["noël","noel","christmas","réveillon","bonne année"],
        "rentree"       : ["rentrée","rentree","back to school"],
        "fete_nat"      : ["fête nationale","national","indépendance","استقلال"],
        "fin_annee"     : ["fin d'année","year end","bilan"],
    }
    for nom, mots in MOTS_CLES.items():
        if any(mot in texte for mot in mots):
            return nom.replace("_"," ").capitalize()

    # Fallback : nommer par date
    MOIS_NOMS = ["","Jan","Fév","Mar","Avr","Mai","Juin",
                 "Juil","Aoû","Sep","Oct","Nov","Déc"]
    return f"Événement récurrent {jour} {MOIS_NOMS[mois]}"


# ════════════════════════════════════════════════════════════════
# MODULE 5  —  ÉVÉNEMENTS PERSONNALISÉS (custom_events.json)
# ════════════════════════════════════════════════════════════════

def charger_evenements_custom() -> list:
    """
    Charge des événements définis manuellement par l'opérateur
    dans data/custom_events.json.

    Format attendu :
    [
      {
        "nom"        : "Lancement produit X",
        "type"       : "custom",
        "recurrence" : "annuel",       ou "ponctuel"
        "mois"       : 4,              (pour annuel)
        "jour"       : 15,
        "multiplicateur": 1.6,
        "description": "Lancement annuel du produit phare"
      }
    ]
    """
    chemin = os.path.join(DATA, "custom_events.json")
    if not os.path.exists(chemin):
        return []
    with open(chemin, encoding="utf-8") as f:
        data = json.load(f)
    info(f"custom_events.json chargé : {len(data)} événement(s) personnalisé(s)")
    return data


# ════════════════════════════════════════════════════════════════
# FONCTION PRINCIPALE  —  CONSTRUCTION DU CALENDRIER COMPLET
# ════════════════════════════════════════════════════════════════

def construire_calendrier(annee_debut: int, annee_fin: int) -> dict:
    """
    Assemble le calendrier complet des événements depuis toutes les sources.
    Retourne un dictionnaire utilisé par 02_feature_engineering.py.
    """

    # Chargement des données historiques
    path_b = os.path.join(OUT, "clean_budget_history.json")
    path_c = os.path.join(OUT, "clean_campagnes.json")

    df_b = pd.read_json(path_b, orient="records") if os.path.exists(path_b) else pd.DataFrame()
    df_c = pd.read_json(path_c, orient="records") if os.path.exists(path_c) else pd.DataFrame()

    title("MODULE 1  —  CALENDRIER ISLAMIQUE")
    islamiques = calculer_calendrier_islamique(annee_debut, annee_fin)
    for e in islamiques:
        ok(f"{e['annee']}  {e['nom']:<18} : {e['date_debut']} → {e['date_fin']}  "
           f"(×{e['multiplicateur']})")

    title("MODULE 2  —  ÉVÉNEMENTS FIXES GRÉGORIENS")
    fixes = calendrier_evenements_fixes(annee_debut, annee_fin)
    noms_uniques = list({e["nom"] for e in fixes})
    for n in noms_uniques:
        ok(f"{n}")

    title("MODULE 3  —  DÉTECTION AUTOMATIQUE PICS RÉCURRENTS")
    if not df_b.empty:
        pics = detecter_pics_recurrents(df_b)
        if pics:
            for p in pics:
                ok(f"Semaine ISO {p['semaine_iso']:>2}  ×{p['multiplicateur']:.1f}  "
                   f"→  détecté sur {p['annees_detectees']} ({p['fiabilite']} ans)")
        else:
            info("Aucun pic récurrent détecté (historique insuffisant ou données uniformes)")
    else:
        info("Historique budget absent — détection ignorée")
        pics = []

    title("MODULE 4  —  DÉTECTION ANNIVERSAIRES DEPUIS CAMPAGNES")
    if not df_c.empty:
        anniversaires = detecter_anniversaires(df_c)
        if anniversaires:
            for a in anniversaires:
                ok(f"Groupe {a['groupe_id']}  {a['nom_evenement']:<20}  "
                   f"{a['label_detecte']}  ×{a['multiplicateur']}  "
                   f"→  {a['annees']}")
        else:
            info("Aucun anniversaire fixe détecté (données insuffisantes)")
    else:
        info("Campagnes absentes — détection anniversaires ignorée")
        anniversaires = []

    title("MODULE 5  —  ÉVÉNEMENTS PERSONNALISÉS (custom_events.json)")
    custom = charger_evenements_custom()
    if not custom:
        info("Aucun fichier custom_events.json trouvé — pour en ajouter :")
        info("  créer data/custom_events.json avec la liste de vos événements")

    # ── Calendrier consolidé ─────────────────────────────────────
    calendrier = {
        "annee_debut"       : annee_debut,
        "annee_fin"         : annee_fin,
        "islamiques"        : islamiques,
        "fixes_gregoriens"  : fixes,
        "pics_recurrents"   : pics,
        "anniversaires"     : anniversaires,
        "custom"            : custom,
        "meta"              : {
            "nb_islamiques"     : len(islamiques),
            "nb_fixes"          : len(fixes),
            "nb_pics_recurrents": len(pics),
            "nb_anniversaires"  : len(anniversaires),
            "nb_custom"         : len(custom),
        }
    }

    return calendrier


# ════════════════════════════════════════════════════════════════
# FONCTIONS UTILITAIRES  —  utilisées par 02_feature_engineering.py
# ════════════════════════════════════════════════════════════════

def get_evenement_pour_date(calendrier: dict, d: date,
                             groupe_id: int = None) -> dict:
    """
    Pour une date donnée, retourne l'événement actif le plus important
    (ou 'normal' si aucun événement).

    Utilisé par feature_engineering pour labelliser chaque semaine.

    Retour :
    {
      "nom"           : "Ramadan",
      "type"          : "islamique",
      "multiplicateur": 1.8,
      "jours_avant"   : 5,    # si l'événement n'a pas encore commencé
      "actif"         : True
    }
    """
    meilleur = {"nom": "normal", "type": "normal", "multiplicateur": 1.0,
                "jours_avant": None, "actif": False}
    meilleur_mult = 1.0

    def tester(evt_debut_str, evt_fin_str, nom, evt_type, mult):
        nonlocal meilleur, meilleur_mult
        try:
            debut = pd.Timestamp(evt_debut_str).date()
            fin   = pd.Timestamp(evt_fin_str).date()
        except:
            return

        # Date dans la fenêtre élargie (avant + pendant + après)
        debut_elargi = debut - timedelta(days=FENETRE_AVANT_EVENEMENT)
        fin_elargi   = fin   + timedelta(days=FENETRE_APRES_EVENEMENT)

        if debut_elargi <= d <= fin_elargi:
            actif       = debut <= d <= fin
            jours_avant = max(0, (debut - d).days) if d < debut else 0
            if mult > meilleur_mult:
                meilleur_mult = mult
                meilleur = {
                    "nom"           : nom,
                    "type"          : evt_type,
                    "multiplicateur": mult,
                    "jours_avant"   : jours_avant,
                    "actif"         : actif,
                }

    # Tester événements islamiques
    for e in calendrier.get("islamiques", []):
        tester(e["date_debut"], e["date_fin"], e["nom"], "islamique", e["multiplicateur"])

    # Tester événements fixes
    for e in calendrier.get("fixes_gregoriens", []):
        tester(e["date_debut"], e["date_fin"], e["nom"], "fixe", e["multiplicateur"])

    # Tester pics récurrents (par numéro de semaine ISO)
    iso_week = d.isocalendar()[1]
    for p in calendrier.get("pics_recurrents", []):
        if p["semaine_iso"] == iso_week:
            if p["multiplicateur"] > meilleur_mult:
                meilleur_mult = p["multiplicateur"]
                meilleur = {
                    "nom"           : f"Pic récurrent S{iso_week}",
                    "type"          : "pic_detecte",
                    "multiplicateur": p["multiplicateur"],
                    "jours_avant"   : 0,
                    "actif"         : True,
                }

    # Tester anniversaires (pour ce groupe)
    for a in calendrier.get("anniversaires", []):
        if groupe_id and a.get("groupe_id") != groupe_id:
            continue
        evt_debut = date(d.year, a["mois"], a["jour"])
        evt_fin   = evt_debut + timedelta(days=1)
        tester(str(evt_debut), str(evt_fin),
               a["nom_evenement"], "anniversaire", a["multiplicateur"])

    # Tester custom
    for e in calendrier.get("custom", []):
        if e.get("recurrence") == "annuel" and "mois" in e and "jour" in e:
            try:
                debut_custom = date(d.year, e["mois"], e["jour"])
                fin_custom   = debut_custom + timedelta(days=e.get("duree_jours", 1))
                tester(str(debut_custom), str(fin_custom),
                       e["nom"], "custom", e.get("multiplicateur", 1.3))
            except:
                pass

    return meilleur


def get_prochain_evenement(calendrier: dict, d: date,
                            horizon_jours: int = 30) -> dict:
    """
    Retourne le prochain événement dans les N prochains jours.
    Utile pour alerter : "Ramadan dans 8 jours — pensez à recharger".
    """
    for delta in range(1, horizon_jours + 1):
        evt = get_evenement_pour_date(calendrier, d + timedelta(days=delta))
        if evt["nom"] != "normal":
            return {**evt, "dans_jours": delta,
                    "date_estimee": str(d + timedelta(days=delta))}
    return {"nom": "Aucun", "dans_jours": None, "date_estimee": None}


# ════════════════════════════════════════════════════════════════
# POINT D'ENTRÉE
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Plage d'années : historique + 1 an futur
    ANNEE_DEBUT = 2023
    ANNEE_FIN   = 2026

    title("CONSTRUCTION DU CALENDRIER DES ÉVÉNEMENTS")
    info(f"Plage couverte : {ANNEE_DEBUT} → {ANNEE_FIN}")

    calendrier = construire_calendrier(ANNEE_DEBUT, ANNEE_FIN)

    # Sauvegarde
    os.makedirs(OUT, exist_ok=True)
    chemin_cal = os.path.join(OUT, "events_calendar.json")
    with open(chemin_cal, "w", encoding="utf-8") as f:
        json.dump(calendrier, f, indent=2, ensure_ascii=False, default=str)
    ok(f"events_calendar.json  →  calendrier complet sauvegardé")

    # Rapport
    title("RÉSUMÉ")
    m = calendrier["meta"]
    log(f"  ┌──────────────────────────────────────────────┐")
    log(f"  │  Événements islamiques    : {m['nb_islamiques']:>4}              │")
    log(f"  │  Événements fixes         : {m['nb_fixes']:>4}              │")
    log(f"  │  Pics récurrents détectés : {m['nb_pics_recurrents']:>4}              │")
    log(f"  │  Anniversaires détectés   : {m['nb_anniversaires']:>4}              │")
    log(f"  │  Événements personnalisés : {m['nb_custom']:>4}              │")
    log(f"  └──────────────────────────────────────────────┘")

    # Démonstration
    title("DÉMONSTRATION — get_evenement_pour_date()")
    from datetime import date as Date
    dates_test = [
        Date(2024, 3, 13),   # Ramadan 2024
        Date(2025, 3, 5),    # Ramadan 2025
        Date(2024, 4, 10),   # Aïd el-Fitr 2024
        Date(2024, 12, 25),  # Réveillon
        Date(2024, 6, 15),   # Normal
        Date(2024, 9, 3),    # Rentrée
    ]
    for d in dates_test:
        evt = get_evenement_pour_date(calendrier, d)
        log(f"  {str(d)}  →  {evt['nom']:<22}  ×{evt['multiplicateur']:.1f}"
            f"  {'[ACTIF]' if evt['actif'] else ''}")

    # Sauvegarde rapport
    with open(os.path.join(OUT, "events_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_log))
    ok("events_report.txt  →  rapport sauvegardé")

    log()
    log("══════════════════════════════════════════════════════════════════")
    log("  CALENDRIER TERMINÉ  —  lancer ensuite : python 02_feature_engineering.py")
    log("══════════════════════════════════════════════════════════════════")