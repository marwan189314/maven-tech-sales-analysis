"""Joins, analysis features and reusable performance summaries."""

import pandas as pd


def integrate_sales(pipeline, accounts, products, sales_teams):
    """Left-join the three dimensions and report match counts at each step."""
    # Chaque triplet contient le nom de la dimension, sa clé commune avec le pipeline et son
    # DataFrame. Le renommage explicite que revenue désigne ici le chiffre d’affaires annuel
    # du client en millions de dollars.
    dimensions = [
        ("products", "product", products),
        ("sales_teams", "sales_agent", sales_teams),
        ("accounts", "account", accounts.rename(columns={"revenue": "account_revenue_musd"})),
    ]
    enriched = pipeline.copy()
    audit = []
    # On enrichit la table étape par étape pour mesurer les effets de chaque jointure
    # séparément.
    for table, key, dimension in dimensions:
        rows_before = len(enriched)
        # Le pipeline est à gauche pour garder chaque opportunité, y compris celles sans
        # compte renseigné. many_to_one exige des clés uniques à droite pour empêcher une
        # multiplication des lignes.
        enriched = enriched.merge(dimension, how="left", on=key,
                                  validate="many_to_one", indicator=True)
        # indicator=True crée _merge. Le masque left_only repère l’absence de correspondance.
        # On distingue ensuite une clé absente (isna) d’une clé renseignée mais inconnue
        # (notna).
        left_only = enriched["_merge"].eq("left_only")
        # On crée une ligne d’audit par dimension. Les sommes de booléens comptent les True.
        # cols_after exclut la colonne technique _merge.
        audit.append({
            "dimension": table,
            "key": key,
            "rows_before": rows_before,
            "rows_after": len(enriched),
            "cols_after": enriched.shape[1] - 1,
            "matched": int((~left_only).sum()),
            "missing_key": int((left_only & enriched[key].isna()).sum()),
            "unknown_key": int((left_only & enriched[key].notna()).sum()),
        })
        # Supprimer _merge permet de réutiliser le même nom d’indicateur à la prochaine
        # jointure. Le résultat contient la table enrichie et le tableau d’audit.
        enriched = enriched.drop(columns="_merge")
    return enriched, pd.DataFrame(audit)


def add_sales_features(opportunities):
    """Add statuses, observed monetary measures and close-date features."""
    sales = opportunities.copy()
    # eq et isin créent des indicateurs booléens par opportunité. La clôture englobe les
    # gains et les pertes.
    sales["is_won"] = sales["deal_stage"].eq("Won")
    sales["is_closed"] = sales["deal_stage"].isin(["Won", "Lost"])
    # where garde la valeur quand le masque est vrai et produit une valeur manquante
    # ailleurs. Dans cet extrait, une perte vaut zéro en revenu et seules les ventes gagnées
    # entrent dans won_value.
    sales["sales_revenue"] = sales["close_value"].where(sales["is_closed"])
    sales["won_value"] = sales["close_value"].where(sales["is_won"])
    # La différence entre deux dates donne un timedelta. .dt.days en extrait les jours
    # calendaires. Si une date manque, la durée est manquante.
    sales["cycle_days"] = (sales["close_date"] - sales["engage_date"]).dt.days
    # Une Period représente tout un mois ou trimestre et sert de clé pour regrouper les
    # clôtures.
    sales["close_month"] = sales["close_date"].dt.to_period("M")
    sales["close_quarter"] = sales["close_date"].dt.to_period("Q")
    # Ce ratio compare le montant réalisé au prix catalogue pour les gains. Les quantités et
    # conditions contractuelles sont inconnues.
    sales["realized_to_list"] = sales["won_value"] / sales["sales_price"]
    return sales


def summarize_sales(sales, group_columns):
    """Compute KPIs from additive totals, retaining undefined denominators."""
    # group_columns peut être un nom de colonne ou une liste. dropna=False garde un groupe
    # pour les clés manquantes et observed=True se limite aux catégories effectivement
    # observées.
    groups = sales.groupby(group_columns, dropna=False, observed=True)
    # L’agrégation nommée suit la forme nouvelle_colonne=(colonne_source, opération). size
    # compte toutes les lignes du groupe et sum sur un booléen compte les True. Moyennes et
    # médianes écartent les valeurs manquantes.
    summary = groups.agg(
        opportunities=("opportunity_id", "size"),
        closed=("is_closed", "sum"),
        won=("is_won", "sum"),
        median_deal_value=("won_value", "median"),
        mean_cycle_days=("cycle_days", "mean"),
        median_cycle_days=("cycle_days", "median"),
    )
    # Les pertes et les dossiers ouverts se déduisent des effectifs. Les effectifs et les
    # recettes sont additifs entre groupes.
    summary["lost"] = summary["closed"] - summary["won"]
    summary["open"] = summary["opportunities"] - summary["closed"]
    # min_count=1 préserve une recette inconnue pour un groupe dont tous les montants sont
    # manquants. Un groupe composé uniquement de pertes a une recette observée égale à zéro.
    summary["revenue"] = groups["sales_revenue"].sum(min_count=1)
    # where remplace les dénominateurs nuls par NaN. Sans clôture, le taux de gain et la
    # recette par clôture sont indéfinis. Sans gain, le montant moyen par gain est indéfini.
    closed_count = summary["closed"].where(summary["closed"].gt(0))
    won_count = summary["won"].where(summary["won"].gt(0))
    # Les trois ratios portent respectivement sur les clôtures, les gains et les clôtures. On
    # divise les totaux du groupe pour donner à toutes les opportunités le même poids.
    summary["win_rate"] = summary["won"] / closed_count
    summary["mean_deal_value"] = summary["revenue"] / won_count
    summary["revenue_per_closed"] = summary["revenue"] / closed_count
    return summary


def compare_with_product_mix(closed, group_columns, product_benchmark):
    """Compare each group's outcomes with expectations at its observed product mix."""
    # product_benchmark fournit un taux de gain et un revenu moyen par clôture pour chaque
    # produit. Le renommage sépare ces références des mesures observées.
    rates = product_benchmark[["win_rate", "revenue_per_closed"]].rename(
        columns={"win_rate": "expected_win", "revenue_per_closed": "expected_revenue"}
    )
    # Chaque opportunité clôturée reçoit les deux références de son produit. Le merge peut
    # chercher product dans l’index nommé du tableau de référence.
    expected = closed.merge(rates, on="product", how="left", validate="many_to_one")
    # Cette assertion exige les deux références pour chaque clôture. Elle évite qu’une
    # moyenne ignore silencieusement les produits sans référence.
    assert expected[["expected_win", "expected_revenue"]].notna().all().all(), (
        "Every closed product needs a benchmark with closed opportunities"
    )
    # La moyenne des références sur les lignes pondère automatiquement chaque produit par son
    # nombre de clôtures dans le groupe. Par exemple, 3 clôtures sur A et 1 sur B donnent (3
    # × taux_A + taux_B) / 4.
    comparison = expected.groupby(group_columns, observed=True).agg(
        closed=("opportunity_id", "size"),
        observed_win_rate=("is_won", "mean"),
        expected_win_rate=("expected_win", "mean"),
        observed_revenue_per_closed=("sales_revenue", "mean"),
        expected_revenue_per_closed=("expected_revenue", "mean"),
    )
    # Une différence de taux de 0,05 équivaut à 5 points de pourcentage. L’écart de revenu
    # conserve l’unité monétaire par clôture. Ces écarts décrivent une comparaison de
    # portefeuilles.
    comparison["win_gap_pp"] = 100 * (
        comparison["observed_win_rate"] - comparison["expected_win_rate"]
    )
    comparison["revenue_gap_per_closed"] = (
        comparison["observed_revenue_per_closed"] - comparison["expected_revenue_per_closed"]
    )
    return comparison
