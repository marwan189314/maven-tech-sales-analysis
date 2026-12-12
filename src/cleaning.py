"""Conservative cleaning for the Maven Analytics CRM tables."""

# Ces fonctions interviennent après l’audit du notebook. Elles reçoivent des DataFrames et
# renvoient des copies nettoyées, ce qui permet de comparer les données avant et après.
import pandas as pd


def clean_pipeline(pipeline):
    """Return a copy with the verified product alias and ISO date types."""
    # On travaille sur une copie pour préserver le tableau brut utilisé par les diagnostics
    # et les assertions.
    cleaned = pipeline.copy()
    # replace cible le libellé exact GTXPro. Le nouveau libellé correspond à la clé de
    # jointure du catalogue products.
    cleaned["product"] = cleaned["product"].replace({"GTXPro": "GTX Pro"})
    # Les colonnes CSV sont converties au format année-mois-jour. Les dates absentes
    # deviennent NaT (date manquante) et errors='raise' interrompt le traitement si une date
    # renseignée est invalide.
    for column in ("engage_date", "close_date"):
        cleaned[column] = pd.to_datetime(cleaned[column], format="%Y-%m-%d", errors="raise")
    return cleaned


def clean_accounts(accounts):
    """Correct the two verified category labels and retain the original records."""
    # Le nettoyage des comptes corrige deux libellés vérifiés en conservant les effectifs,
    # les valeurs manquantes et la clé account.
    cleaned = accounts.copy()
    # Le dictionnaire passé à replace associe l’ancien libellé à sa correction. Chaque
    # remplacement porte uniquement sur la colonne concernée.
    cleaned["sector"] = cleaned["sector"].replace({"technolgy": "technology"})
    cleaned["office_location"] = cleaned["office_location"].replace({"Philipines": "Philippines"})
    return cleaned
