# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Localised user-facing strings for report generation.

This module defines :class:`Lexicon`, a frozen dataclass holding every
user-facing string used to build a report, and :data:`LEXICON`, a mapping from
a language code to a complete :class:`Lexicon` instance. Keeping all report text
here (never in the rendering code) makes the reports localisable.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Lexicon:
    """All user-facing strings used to generate a report in one language."""

    # Header / footer (templates take ``version`` and ``commit``)
    header_line: str
    disclaimer: str

    # Default values for report parameters
    default_title: str
    # Template taking ``use_case_name`` and ``mias``
    run_mia_title: str
    default_generated_by: str
    default_model_wrapper: str
    default_target_model_name: str

    # Metadata section
    metadata_heading: str
    operator_metadata: str
    execution_metadata: str
    use_case_metadata: str
    generated_by: str
    used_commit: str
    generation_date: str
    random_state: str
    random_state_unspecified: str
    target_model: str
    model_wrapper: str
    audit_set: str
    audit_set_unknown: str
    # Template taking ``n_samples``, ``n_members`` and ``n_non_members``
    audit_set_summary: str
    commit_unavailable: str

    # Metrics section
    metrics_heading: str
    metrics_explanation: str
    mia_column: str
    # Metric name -> description
    metric_descriptions: dict[str, str]
    # Template for the description of a TPR metric: placeholders are ``fpr`` (as written in the metric
    # name, e.g. ``1`` or ``0.01``), ``n_measurable`` (smallest number of non-members for the FPR to be
    # measurable, i.e. ceil(1/FPR)) and ``n_recommended`` (ceil(10/FPR), rule of thumb for a reliable
    # estimate)
    tpr_metric_description: str
    # Value shown for a metric that could not be computed (e.g. a TPR at an FPR the audit set cannot measure)
    metric_unavailable: str
    # Template taking ``n_non_members`` and ``min_measurable_fpr``: note appended to the metrics section
    # when at least one metric could not be computed
    tpr_measurability_note: str

    # Sections and image alt texts
    roc_heading: str
    roc_alt: str
    scores_heading: str
    scores_alt: str

    # ROC figure
    roc_title: str
    roc_zoom_title: str
    chance_level: str
    fpr_label: str
    fpr_label_log: str
    tpr_label: str
    tpr_label_log: str
    # Template taking ``fpr`` (as written in the metric name): legend label of the vertical line at the
    # false positive rate of a reported TPR metric
    fpr_vline_label: str
    # Template taking ``name``, ``auc`` and ``standard_error``
    roc_legend_entry: str

    # Score distribution figure
    member: str
    non_member: str
    membership: str
    mia_score: str
    count: str

    # Reconstruction report (the metric names Precision, Count, #Candidates and #Targets are the keys of the
    # results, kept as-is in both languages)
    recon_default_title: str
    recon_generated_by: str
    recon_attack_column: str
    recon_distance_threshold_column: str
    recon_targeted_column: str
    # Metric name -> description
    recon_metric_descriptions: dict[str, str]

    # Section "Precision / Count varying the score threshold τ"
    recon_pr_tau_heading: str
    recon_pr_tau_paragraph: str
    recon_pr_tau_alt: str
    recon_pr_tau_suptitle: str

    # Figure axes, shared by the reconstruction figures
    recon_precision_ylabel: str
    recon_count_matched_xlabel: str
    recon_tau_xlabel: str
    recon_mean_tau_ylabel: str

    # Section "Distance to the closest eligible target" (heading also used as the figure x axis label)
    recon_distance_hist_heading: str
    recon_distance_hist_paragraph: str
    recon_distance_hist_alt: str
    # Template taking ``edge`` and ``count``
    recon_distance_hist_overflow: str
    # Template taking ``n``
    recon_distance_hist_no_target: str

    # Section "Score distribution below/above the distance threshold"
    recon_tau_split_heading: str
    recon_tau_split_paragraph: str
    recon_tau_split_alt: str
    # Templates taking ``threshold``
    recon_tau_split_below: str
    recon_tau_split_above: str
    recon_tau_split_no_target_suffix: str

    # Section "Representative pairs"
    recon_pairs_heading: str
    recon_pairs_paragraph: str
    recon_pair_reconstructed: str
    recon_pair_target: str
    recon_pair_distance: str
    recon_pair_score: str
    recon_pair_reconstructed_text: str
    recon_pair_target_text: str
    recon_pairs_none: str
    # Category key -> label
    recon_pair_categories: dict[str, str]
    # Templates taking ``index``
    recon_pair_figure_reconstructed: str
    recon_pair_figure_target: str
    # Template taking ``distance`` and ``score``
    recon_pair_caption: str

    # Section "Most vulnerable auxiliary knowledge"
    recon_per_k_heading: str
    # Template taking ``n_top_k``
    recon_per_k_paragraph: str
    recon_per_k_precision_count_explanation: str
    # Template taking ``top_k`` and ``n_k``
    recon_per_k_top_line: str
    # Template taking ``threshold``
    recon_per_k_figure_caption: str
    recon_per_k_alt: str
    recon_per_k_all: str
    # Template taking ``name`` and ``threshold``
    recon_per_k_title: str

    # Figures without any result
    recon_empty_figure: str
    recon_unsupported_image: str


LEXICON = {
    "en": Lexicon(
        header_line="Report generated by PANAME official v{version} (Build {commit}).",
        disclaimer=(
            "Report generated by PANAME official v{version} (Build {commit}). "
            "This report is a technical decision-making tool and does not constitute "
            "a certification of legal compliance issued by the CNIL."
        ),
        default_title="MIA Report",
        run_mia_title="MIA Report — run {use_case_name} with MIA {mias}",
        default_generated_by="Entity name not specified",
        default_model_wrapper="Model Wrapper not specified",
        default_target_model_name="Target model not specified",
        metadata_heading="Metadata",
        operator_metadata="Operator Metadata",
        execution_metadata="Execution Metadata",
        use_case_metadata="Use-case Metadata",
        generated_by="Generated by",
        used_commit="Used Paname commit",
        generation_date="Report generation date",
        random_state="Random state",
        random_state_unspecified="Random state not specified",
        target_model="Target model",
        model_wrapper="Model wrapper",
        audit_set="Audit set",
        audit_set_unknown="Unknown",
        audit_set_summary="{n_samples} samples ({n_members} members / {n_non_members} non-members)",
        commit_unavailable="Could not retrieve",
        metrics_heading="Metrics",
        metrics_explanation=(
            "The standard error of each metric is reported in brackets. "
            r"\* (resp. \*\*) indicates significance at the 5% (resp. 1%) level."
        ),
        mia_column="MIA",
        metric_descriptions={
            "AUC": (
                "Illustrates the performance of the classifier : formally, it is the area under the TPR@FPR curve "
                "for different values of FPR. Probabilistically, one can interpret that as the probability, given a "
                "{member, non-member} pair, that the mia score of the member is higher than the mia score of the "
                "non-member"
            ),
        },
        tpr_metric_description=(
            "Fraction of members that are classified as such when choosing an operating point where only "
            "{fpr}% of actual non-members are classified as members. Requires at least {n_measurable} "
            "non-members in the audit set to be measurable (at least {n_recommended} recommended for a "
            "reliable estimate)."
        ),
        metric_unavailable="n/a",
        tpr_measurability_note=(
            "Note: at least one metric could not be computed and is reported as n/a. With "
            "{n_non_members} non-members in the audit set, the smallest measurable FPR is {min_measurable_fpr}%, "
            "so a TPR at a lower FPR cannot be measured. To report a TPR at a given FPR, the audit set must "
            "contain at least 1/FPR non-members (at least 10/FPR recommended for a reliable estimate)."
        ),
        roc_heading="ROC Curves",
        roc_alt="ROC curves",
        scores_heading="Score Distributions",
        scores_alt="Score distributions",
        roc_title="ROC Curve",
        roc_zoom_title="ROC Curve (low-FPR zoom)",
        chance_level="Chance level",
        fpr_label="False Positive Rate",
        fpr_label_log="False Positive Rate (log scale)",
        tpr_label="True Positive Rate",
        tpr_label_log="True Positive Rate (log scale)",
        fpr_vline_label="FPR={fpr}%",
        roc_legend_entry="{name} (AUC={auc:.3f}$\\pm${standard_error:.3f})",
        member="Member",
        non_member="Non-Member",
        membership="Membership",
        mia_score="MIA Score",
        count="Count",
        recon_default_title="Reconstruction Report",
        recon_generated_by="Generated_by",
        recon_attack_column="Extraction technique",
        recon_distance_threshold_column="Distance threshold δ",
        recon_targeted_column="Targeted",
        recon_metric_descriptions={
            "Precision": "Fraction of the retained reconstructed samples matching at least one eligible target "
            "sample (distance <= distance threshold δ). In targeted attacks, the eligible targets of a candidate "
            "generated from auxiliary knowledge k are the targets of k; otherwise, every target is eligible.",
            "Count": "Number of distinct target samples matched (distance <= distance threshold δ) by at least "
            "one retained reconstructed sample. A single reconstructed sample may match several targets. Every "
            "candidate is compared to every target, whatever their k. In targeted attacks, a target consistent "
            "with several k appears once per k, and is counted once per k.",
            "#Candidates": (
                "Number of retained reconstructed samples, i.e. not filtered out by the attack (score > -inf)."
            ),
            "#Targets": "Number of samples in the target dataset (in targeted attacks, one per (target, k) pair).",
        },
        recon_pr_tau_heading="Precision / Count varying the score threshold τ",
        recon_pr_tau_paragraph=(
            "One plot per attack. Each point keeps the retained candidates with a normalized score >= τ (scores "
            "are min-max normalized between 0 and 1), at the distance threshold δ given in the legend."
        ),
        recon_pr_tau_alt="Precision / Count curves varying the score threshold",
        recon_pr_tau_suptitle="Precision / Count, varying the score threshold τ (at distance threshold δ)",
        recon_precision_ylabel="Precision",
        recon_count_matched_xlabel="Count (matched targets)",
        recon_tau_xlabel="Normalized score (τ)",
        recon_mean_tau_ylabel="Mean τ (± std)",
        recon_distance_hist_heading="Distance to the closest eligible target",
        recon_distance_hist_paragraph=(
            "Histogram of the distance from each retained candidate to its closest eligible target (with the same "
            "auxiliary knowledge k in targeted attacks, any target otherwise), between 0 and 6 times the distance "
            "threshold δ (dashed line); a distance equal to the upper edge of a bin falls in this bin, so a "
            "distance equal to δ is left of the line, like successes. The candidates beyond 6δ are grouped in the "
            "hatched bin on the right, and the number of candidates without a finite distance to an eligible "
            "target, which are not shown, is given in the legend. Superposed on a second axis, the mean of the "
            "normalized score (τ) of the candidates in each bin, with error bars of one standard deviation."
        ),
        recon_distance_hist_alt="Distance to the closest eligible target",
        recon_distance_hist_overflow="> {edge:g} (6δ): {count}",
        recon_distance_hist_no_target="no eligible target: {n}",
        recon_tau_split_heading="Score distribution below/above the distance threshold",
        recon_tau_split_paragraph=(
            "Histogram of the normalized score (τ) of the retained candidates, split between the candidates "
            "at a distance from their closest eligible target below or equal to the distance threshold δ of the "
            "attack (its successes), and the other candidates (above it, or without any eligible target)."
        ),
        recon_tau_split_alt="Score distribution below/above the distance threshold",
        recon_tau_split_below="≤ δ = {threshold:g}",
        recon_tau_split_above="> δ = {threshold:g}",
        recon_tau_split_no_target_suffix=" or no eligible target",
        recon_pairs_heading="Representative pairs",
        recon_pairs_paragraph=(
            "Each retained candidate is paired with its closest eligible target (with the same k in targeted "
            "attacks); the pairs of each category are selected among all the candidates, whatever their k."
        ),
        recon_pair_reconstructed="Reconstructed",
        recon_pair_target="Target",
        recon_pair_distance="Distance",
        recon_pair_score="Score (normalized)",
        recon_pair_reconstructed_text="Reconstructed text",
        recon_pair_target_text="Target text",
        recon_pairs_none="No such pair.",
        recon_pair_categories={
            "success_closest_to_threshold": "Successful reconstructions closest to the distance threshold δ "
            "(largest distances)",
            "success_closest_to_target": "Successful reconstructions closest to their target (smallest distances)",
            "failure_closest_to_threshold": "Failed reconstructions closest to the distance threshold δ "
            "(smallest distances)",
            "around_1.5_threshold": "Reconstructions with a distance closest to 1.5δ",
            "around_2_threshold": "Reconstructions with a distance closest to 2δ",
        },
        recon_pair_figure_reconstructed="Reconstructed #{index}",
        recon_pair_figure_target="Target #{index}",
        recon_pair_caption="distance={distance:.4f}, score={score:.4f}",
        recon_per_k_heading="Most vulnerable auxiliary knowledge",
        recon_per_k_paragraph=(
            "For each targeted attack, the {n_top_k} values of the auxiliary knowledge k with the highest "
            "Count, then the highest Precision. The metrics of every k are in the results of the attack "
            '(`results["per_k"]`) and in their CSV and JSON exports.'
        ),
        recon_per_k_precision_count_explanation=(
            "Precision only considers the candidates generated from k, compared to the targets of k. Count "
            "considers the targets of k matched by a candidate generated from any k: a k may thus have a count "
            "above 0 with a precision of 0, or without any candidate."
        ),
        recon_per_k_top_line="Top {top_k} of {n_k} values of k:",
        recon_per_k_figure_caption=(
            "Curves varying the score threshold τ, at the distance threshold δ = {threshold:g}, "
            "aggregated over all k (thick black line) and for each of these k:"
        ),
        recon_per_k_alt="Precision / Count curves of the most vulnerable auxiliary knowledge",
        recon_per_k_all="all k (aggregated)",
        recon_per_k_title=(
            "{name}: Precision / Count of the most vulnerable k\n"
            "varying the score threshold τ (at fixed distance threshold δ = {threshold:g})"
        ),
        recon_empty_figure="No extraction technique to report",
        recon_unsupported_image="unsupported\nimage format",
    ),
    "fr": Lexicon(
        header_line="Rapport généré par PANAME v{version} (Build {commit}) officiel.",
        disclaimer=(
            "Rapport généré par PANAME v{version} (Build {commit}) officiel. "
            "Ce rapport est un outil d'aide à la décision technique et ne constitue pas "
            "une certification de conformité juridique délivrée par la CNIL."
        ),
        default_title="Rapport MIA",
        run_mia_title="Rapport MIA — exécution de {use_case_name} avec MIA {mias}",
        default_generated_by="Nom de l'entité non spécifié",
        default_model_wrapper="Wrapper de modèle non spécifié",
        default_target_model_name="Modèle cible non spécifié",
        metadata_heading="Métadonnées",
        operator_metadata="Métadonnées de l'opérateur",
        execution_metadata="Métadonnées d'exécution",
        use_case_metadata="Métadonnées du cas d'usage",
        generated_by="Généré par",
        used_commit="Commit Paname utilisé",
        generation_date="Date de génération du rapport",
        random_state="Graine aléatoire",
        random_state_unspecified="Graine aléatoire non spécifiée",
        target_model="Modèle cible",
        model_wrapper="Wrapper de modèle",
        audit_set="Jeu d'audit",
        audit_set_unknown="Inconnu",
        audit_set_summary="{n_samples} échantillons ({n_members} membres / {n_non_members} non-membres)",
        commit_unavailable="Récupération impossible",
        metrics_heading="Métriques",
        metrics_explanation=(
            "L'erreur standard de chaque métrique est indiquée entre parenthèses. "
            r"\* (resp. \*\*) indique une significativité au seuil de 5 % (resp. 1 %)."
        ),
        mia_column="MIA",
        metric_descriptions={
            "AUC": (
                "Illustre la performance du classifieur : formellement, il s'agit de l'aire sous la courbe "
                "TPR@FPR pour différentes valeurs de FPR. Probabilistiquement, on peut l'interpréter comme la "
                "probabilité, étant donné un couple {membre, non-membre}, que le score MIA du membre soit "
                "supérieur à celui du non-membre"
            ),
        },
        tpr_metric_description=(
            "Proportion de membres correctement identifiés comme tels lorsque l'on choisit un point de "
            "fonctionnement où seulement {fpr}% des non-membres réels sont classés comme membres. Nécessite "
            "au moins {n_measurable} non-membres dans le jeu d'audit pour être mesurable (au moins "
            "{n_recommended} recommandés pour une estimation fiable)."
        ),
        metric_unavailable="n.d.a.",
        tpr_measurability_note=(
            "Note : au moins une métrique n'a pas pu être calculée et est indiquée n.d.a. Avec "
            "{n_non_members} non-membres dans le jeu d'audit, le FPR le plus petit mesurable est "
            "{min_measurable_fpr} %, si bien qu'un TPR à un FPR plus faible ne peut pas être mesuré. Pour "
            "rapporter un TPR à un FPR donné, le jeu d'audit doit contenir au moins 1/FPR non-membres (au "
            "moins 10/FPR recommandés pour une estimation fiable)."
        ),
        roc_heading="Courbes ROC",
        roc_alt="Courbes ROC",
        scores_heading="Distributions des scores",
        scores_alt="Distributions des scores",
        roc_title="Courbe ROC",
        roc_zoom_title="Courbe ROC (zoom sur les faibles FPR)",
        chance_level="Niveau du hasard",
        fpr_label="Taux de faux positifs",
        fpr_label_log="Taux de faux positifs (échelle log)",
        tpr_label="Taux de vrais positifs",
        tpr_label_log="Taux de vrais positifs (échelle log)",
        fpr_vline_label="FPR={fpr}%",
        roc_legend_entry="{name} (AUC={auc:.3f}$\\pm${standard_error:.3f})",
        member="Membre",
        non_member="Non-membre",
        membership="Appartenance",
        mia_score="Score MIA",
        count="Effectif",
        recon_default_title="Rapport de reconstruction",
        recon_generated_by="Généré par",
        recon_attack_column="Technique d'extraction",
        recon_distance_threshold_column="Seuil de distance δ",
        recon_targeted_column="Ciblée",
        recon_metric_descriptions={
            "Precision": "Fraction des échantillons reconstruits retenus appariant au moins un échantillon cible "
            "éligible (distance <= seuil de distance δ). Dans les attaques ciblées, les cibles éligibles d'un "
            "candidat généré depuis la connaissance auxiliaire k sont les cibles de k ; sinon, toute cible est "
            "éligible.",
            "Count": "Nombre d'échantillons cibles distincts appariés (distance <= seuil de distance δ) par au "
            "moins un échantillon reconstruit retenu. Un même échantillon reconstruit peut en apparier plusieurs. "
            "Chaque candidat est comparé à chaque cible, quel que soit leur k. Dans les attaques ciblées, une "
            "cible cohérente avec plusieurs k apparaît une fois par k, et est comptée une fois par k.",
            "#Candidates": (
                "Nombre d'échantillons reconstruits retenus, c'est-à-dire non filtrés par l'attaque (score > -inf)."
            ),
            "#Targets": (
                "Nombre d'échantillons dans le jeu de données cible (dans les attaques ciblées, un par paire "
                "(cible, k))."
            ),
        },
        recon_pr_tau_heading="Précision / Effectif en fonction du seuil de score τ",
        recon_pr_tau_paragraph=(
            "Un graphique par attaque. Chaque point conserve les candidats retenus dont le score normalisé est "
            ">= τ (les scores sont normalisés min-max entre 0 et 1), au seuil de distance δ indiqué dans la "
            "légende."
        ),
        recon_pr_tau_alt="Courbes de précision / effectif en fonction du seuil de score",
        recon_pr_tau_suptitle="Précision / Effectif, en fonction du seuil de score τ (au seuil de distance δ)",
        recon_precision_ylabel="Précision",
        recon_count_matched_xlabel="Effectif (cibles appariées)",
        recon_tau_xlabel="Score normalisé (τ)",
        recon_mean_tau_ylabel="τ moyen (± écart-type)",
        recon_distance_hist_heading="Distance à la cible éligible la plus proche",
        recon_distance_hist_paragraph=(
            "Histogramme de la distance entre chaque candidat retenu et sa cible éligible la plus proche (de même "
            "connaissance auxiliaire k dans les attaques ciblées, toute cible sinon), entre 0 et 6 fois le seuil "
            "de distance δ (ligne pointillée) ; une distance égale au bord supérieur d'une classe tombe dans "
            "cette classe, donc une distance égale à δ est à gauche de la ligne, comme les succès. Les candidats "
            "au-delà de 6δ sont regroupés dans la classe hachurée à droite, et le nombre de candidats sans "
            "distance finie à une cible éligible, qui ne sont pas affichés, est indiqué dans la légende. "
            "Superposée sur un second axe, la moyenne du score normalisé (τ) des candidats de chaque classe, avec "
            "des barres d'erreur d'un écart-type."
        ),
        recon_distance_hist_alt="Distance à la cible éligible la plus proche",
        recon_distance_hist_overflow="> {edge:g} (6δ) : {count}",
        recon_distance_hist_no_target="aucune cible éligible : {n}",
        recon_tau_split_heading="Distribution des scores en dessous/au-dessus du seuil de distance",
        recon_tau_split_paragraph=(
            "Histogramme du score normalisé (τ) des candidats retenus, séparé entre les candidats dont la "
            "distance à leur cible éligible la plus proche est inférieure ou égale au seuil de distance δ de "
            "l'attaque (ses succès), et les autres candidats (au-dessus, ou sans aucune cible éligible)."
        ),
        recon_tau_split_alt="Distribution des scores en dessous/au-dessus du seuil de distance",
        recon_tau_split_below="≤ δ = {threshold:g}",
        recon_tau_split_above="> δ = {threshold:g}",
        recon_tau_split_no_target_suffix=" ou aucune cible éligible",
        recon_pairs_heading="Paires représentatives",
        recon_pairs_paragraph=(
            "Chaque candidat retenu est apparié à sa cible éligible la plus proche (de même k dans les attaques "
            "ciblées) ; les paires de chaque catégorie sont sélectionnées parmi tous les candidats, quel que "
            "soit leur k."
        ),
        recon_pair_reconstructed="Reconstruit",
        recon_pair_target="Cible",
        recon_pair_distance="Distance",
        recon_pair_score="Score (normalisé)",
        recon_pair_reconstructed_text="Texte reconstruit",
        recon_pair_target_text="Texte cible",
        recon_pairs_none="Aucune paire.",
        recon_pair_categories={
            "success_closest_to_threshold": "Reconstructions réussies les plus proches du seuil de distance δ "
            "(plus grandes distances)",
            "success_closest_to_target": "Reconstructions réussies les plus proches de leur cible "
            "(plus petites distances)",
            "failure_closest_to_threshold": "Reconstructions échouées les plus proches du seuil de distance δ "
            "(plus petites distances)",
            "around_1.5_threshold": "Reconstructions dont la distance est la plus proche de 1,5δ",
            "around_2_threshold": "Reconstructions dont la distance est la plus proche de 2δ",
        },
        recon_pair_figure_reconstructed="Reconstruit #{index}",
        recon_pair_figure_target="Cible #{index}",
        recon_pair_caption="distance={distance:.4f}, score={score:.4f}",
        recon_per_k_heading="Connaissances auxiliaires les plus vulnérables",
        recon_per_k_paragraph=(
            "Pour chaque attaque ciblée, les {n_top_k} valeurs de la connaissance auxiliaire k avec le Count le "
            "plus élevé, puis la Precision la plus élevée. Les métriques de chaque k se trouvent dans les "
            'résultats de l\'attaque (`results["per_k"]`) et dans leurs exports CSV et JSON.'
        ),
        recon_per_k_precision_count_explanation=(
            "La métrique Precision ne compare que les candidats générés depuis k avec les cibles de k. La "
            "métrique Count compte les cibles de k appariées par un candidat généré depuis n'importe quel k : un "
            "k peut ainsi avoir un count supérieur à 0 avec une précision de 0, ou sans aucun candidat."
        ),
        recon_per_k_top_line="Top {top_k} sur {n_k} valeurs de k :",
        recon_per_k_figure_caption=(
            "Courbes en fonction du seuil de score τ, au seuil de distance δ = {threshold:g}, "
            "agrégées sur tous les k (ligne noire épaisse) et pour chacun de ces k :"
        ),
        recon_per_k_alt="Courbes de précision / effectif des connaissances auxiliaires les plus vulnérables",
        recon_per_k_all="tous k (agrégé)",
        recon_per_k_title=(
            "{name} : Précision / Effectif des k les plus vulnérables\n"
            "en fonction du seuil de score τ (seuil de distance δ fixe = {threshold:g})"
        ),
        recon_empty_figure="Aucune technique d'extraction à rapporter",
        recon_unsupported_image="format d'image\nnon pris en charge",
    ),
}
