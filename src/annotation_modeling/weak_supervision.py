from __future__ import annotations

import re
from dataclasses import dataclass

from annotation_modeling.io_utils import ensure_serializable_label_list


def _contains(text: str, needles: list[str]) -> bool:
    lowered = text.lower()
    return any(needle in lowered for needle in needles)


def _regex(text: str, patterns: list[str]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


DISEASE_RULES = {
    "covid_19": ["covid", "sars-cov-2", "coronavirus disease 2019"],
    "influenza": ["influenza", "flu vaccine", "flu vaccines"],
    "human_papillomavirus": ["human papillomavirus", " hpv", "hpv "],
    "measles": ["measles"],
    "rubella": ["rubella"],
    "dengue": ["dengue"],
    "hepatitis_B": ["hepatitis b"],
    "tetanus": ["tetanus"],
    "tuberculosis": ["tuberculosis", " tb "],
    "hiv_aids": ["hiv", "aids"],
    "rabies": ["rabies"],
    "multiple_sclerosis": ["multiple sclerosis"],
    "melanoma": ["melanoma"],
    "vaccine_preventable_diseases": ["vaccine-preventable disease", "vaccine preventable disease"],
}

TOPIC_RULES = {
    "acceptance": ["acceptance", "acceptability", "attitude", "knowledge", "awareness", "hesitancy", "intention"],
    "coverage": ["coverage", "uptake", "immunization rates", "vaccination rates"],
    "safety": ["safety", "adverse event", "adverse events", "adverse effect", "adverse effects"],
    "efficacy_effectiveness": ["efficacy", "effectiveness", "vaccine effectiveness", "vaccine efficacy"],
    "risk_factor": ["risk factor", "risk factors", "determinants", "predictors"],
    "immunogenicity": ["immunogenicity", "antibody response", "seroconversion"],
    "economic_aspects": ["cost", "economic", "cost-effectiveness", "cost effectiveness", "budget impact"],
    "administration": ["dose schedule", "dose schedules", "booster", "administration", "route of administration"],
    "ethical_issues": ["ethical", "equity", "inequity", "minority population", "racial disparity", "ethnic disparity"],
    "modelling": ["modelling", "modeling", "simulation", "mathematical model", "transmission model", "agent-based"],
    "vaccination": ["vaccination program", "vaccination campaign", "vaccine policy"],
}

POPULATION_RULES = {
    "adults": ["adult", "adults"],
    "adolescents": ["adolescent", "adolescents", "teenager", "teenagers"],
    "children": ["child", "children", "pediatric", "paediatric", "infant", "infants"],
    "pregnant_women": ["pregnant", "pregnant women", "maternal"],
    "parents_caregivers": ["parents", "caregivers", "caregiver", "guardians"],
    "healthcare_workers": ["healthcare worker", "healthcare workers", "health worker", "health workers", "nurse", "physician"],
    "immunocompromised": ["immunocompromised", "immunosuppressed", "transplant recipients"],
    "newborn": ["newborn", "newborns", "neonate", "neonates"],
    "all_age_groups": ["all ages", "all age groups", "general population"],
}

OUTCOME_RULES = {
    "infection": ["infection", "incidence", "case incidence", "sars-cov-2 infection"],
    "death": ["mortality", "death", "deaths", "fatality"],
    "hospitalization": ["hospitalization", "hospitalisation", "admission to hospital"],
    "icu": ["icu", "intensive care", "critical care"],
    "other": ["quality of life", "adverse events", "complications"],
}

STUDY_TYPE_RULES = {
    "RCT": ["randomized controlled trial", "randomised controlled trial", "rct"],
    "cohort": ["cohort"],
    "cross_sectional": ["cross-sectional", "cross sectional"],
    "case_control": ["case-control", "case control"],
    "case_series": ["case series"],
    "mixed_method": ["mixed methods", "mixed-method", "mixed method"],
    "qualitative": ["qualitative", "interview study", "focus group"],
}

REVIEW_TYPE_RULES = {
    "systematic_review": ["systematic review", "living systematic review"],
    "meta_analysis": ["meta-analysis", "meta analysis"],
}


@dataclass
class WeakLabelResult:
    labels: dict[str, list[str] | str | None]
    votes: dict[str, list[dict]]
    task_confidences: dict[str, float]


TOPIC_CONFIDENCE = {
    "acceptance": 0.75,
    "coverage": 0.8,
    "safety": 0.75,
    "efficacy_effectiveness": 0.7,
    "risk_factor": 0.7,
    "immunogenicity": 0.9,
    "economic_aspects": 0.9,
    "administration": 0.75,
    "ethical_issues": 0.85,
    "modelling": 0.35,
    "vaccination": 0.45,
}

POPULATION_CONFIDENCE = {
    "adults": 0.7,
    "adolescents": 0.8,
    "children": 0.8,
    "pregnant_women": 0.85,
    "parents_caregivers": 0.82,
    "healthcare_workers": 0.85,
    "immunocompromised": 0.85,
    "newborn": 0.85,
    "all_age_groups": 0.55,
}

OUTCOME_CONFIDENCE = {
    "infection": 0.68,
    "death": 0.72,
    "hospitalization": 0.72,
    "icu": 0.74,
    "other": 0.35,
}

STUDY_TYPE_CONFIDENCE = {
    "RCT": 0.9,
    "cohort": 0.55,
    "cross_sectional": 0.7,
    "case_control": 0.7,
    "case_series": 0.65,
    "mixed_method": 0.88,
    "qualitative": 0.88,
}

REVIEW_TYPE_CONFIDENCE = {
    "systematic_review": 0.95,
    "meta_analysis": 0.92,
}


def _infer_population_labels(text: str) -> list[str]:
    collected: list[str] = []
    for label, needles in POPULATION_RULES.items():
        if _contains(text, needles):
            collected.append(label)

    if _regex(text, [r"\bparents?\b", r"\bcaregivers?\b", r"\bguardians?\b", r"\bteachers?\b"]):
        collected.append("parents_caregivers")

    if _regex(
        text,
        [
            r"\ball age groups?\b",
            r"\ball ages\b",
            r"\bgeneral population\b",
            r"\bpopulation-wide\b",
            r"\bpopulation level\b",
        ],
    ):
        collected.append("all_age_groups")

    return ensure_serializable_label_list(collected)


def _infer_topic_labels(text: str) -> list[str]:
    labels: list[str] = []
    if _regex(
        text,
        [
            r"\bacceptance\b",
            r"\bacceptability\b",
            r"\bhesitancy\b",
            r"\bwillingness\b",
            r"\bintention to vaccinate\b",
            r"\baccepting to vaccinate\b",
            r"\bknowledge, attitudes? and practices\b",
        ],
    ):
        labels.append("acceptance")
    if _regex(text, [r"\bvaccin(?:e|ation) coverage\b", r"\bimmuni[sz]ation coverage\b", r"\bvaccine uptake\b", r"\bvaccination rates?\b", r"\bimmuni[sz]ation rates?\b"]):
        labels.append("coverage")
    if _regex(text, [r"\bsafety\b", r"\badverse events?\b", r"\badverse effects?\b", r"\bside effects?\b", r"\breactogenicity\b", r"\bguillain[- ]barre\b"]):
        labels.append("safety")
    if _regex(
        text,
        [
            r"\bvaccine effectiveness\b",
            r"\bvaccine efficacy\b",
            r"\beffectiveness against\b",
            r"\befficacy against\b",
            r"\bprotective effectiveness\b",
            r"\bvaccine\b.{0,40}\beffectiveness\b",
            r"\beffectiveness\b.{0,40}\bvaccine\b",
            r"\bevaluates? effectiveness\b",
        ],
    ):
        labels.append("efficacy_effectiveness")
    if _regex(text, [r"\brisk factors?\b", r"\bdeterminants?\b", r"\bpredictors?\b", r"\bfactors associated with\b", r"\bassociated factors\b"]):
        labels.append("risk_factor")
    if _regex(text, [r"\bimmunogenicity\b", r"\bantibody response\b", r"\bseroconversion\b", r"\bimmune response\b"]):
        labels.append("immunogenicity")
    if _regex(text, [r"\bcost[- ]effectiveness\b", r"\bbudget impact\b", r"\beconomic evaluation\b", r"\bcost analysis\b"]):
        labels.append("economic_aspects")
    if _regex(text, [r"\bdose schedules?\b", r"\bdosing schedule\b", r"\bbooster doses?\b", r"\broute of administration\b", r"\bfractional doses?\b"]):
        labels.append("administration")
    if _regex(text, [r"\bethic", r"\bequity\b", r"\binequity\b", r"\bracial disparit", r"\bethnic disparit", r"\bminority populations?\b"]):
        labels.append("ethical_issues")
    if _regex(text, [r"\bmodelling\b", r"\bmodeling\b", r"\bsimulation\b", r"\bmathematical model", r"\btransmission model", r"\bagent-based\b"]):
        labels.append("modelling")
    if _regex(text, [r"\bvaccination program", r"\bvaccination campaign", r"\bvaccine policy", r"\bimmuni[sz]ation policy"]):
        labels.append("vaccination")
    return ensure_serializable_label_list(labels)


def _infer_outcome_labels(text: str) -> list[str]:
    labels: list[str] = []
    if _regex(text, [r"\binfection rates?\b", r"\bsars-cov-2 infection\b", r"\bincidence of infection\b", r"\blaboratory-confirmed infection\b", r"\bprotection against infection\b", r"\bprevent infection\b"]):
        labels.append("infection")
    if _regex(text, [r"\bmortality\b", r"\bmortality rates?\b", r"\bfatality\b", r"\bfatalities\b", r"\brisk of death\b", r"\bprevent deaths?\b"]):
        labels.append("death")
    if _regex(
        text,
        [
            r"\bhospitali[sz]ation rates?\b",
            r"\brisk of hospitali[sz]ation\b",
            r"\bhospital admissions?\b",
            r"\bprevent hospitali[sz]ation\b",
            r"\bhospitali[sz]ation outcomes?\b",
            r"\bhospitali[sz]ations?\b",
        ],
    ):
        labels.append("hospitalization")
    if _regex(text, [r"\bicu admissions?\b", r"\bintensive care unit admissions?\b", r"\bcritical care admissions?\b"]):
        labels.append("icu")
    if _regex(text, [r"\bquality of life\b", r"\bcomplications\b", r"\bfunctional outcomes?\b"]):
        labels.append("other")
    return ensure_serializable_label_list(labels)


def _infer_study_type_labels(text: str) -> list[str]:
    labels: list[str] = []
    if _regex(text, [r"\brandomi[sz]ed controlled trials?\b", r"\brcts?\b", r"\btrial\b"]):
        labels.append("RCT")
    if _regex(text, [r"\bcohort\b", r"\bprospective\b", r"\bretrospective\b", r"\blongitudinal\b"]):
        labels.append("cohort")
    if _regex(text, [r"\bcross[- ]sectional\b", r"\bsurvey\b", r"\bquestionnaire\b"]):
        labels.append("cross_sectional")
    if _regex(text, [r"\bcase[- ]control\b"]):
        labels.append("case_control")
    if _regex(text, [r"\bcase series\b", r"\bcase reports?\b"]):
        labels.append("case_series")
    if _regex(text, [r"\bmixed methods?\b", r"\bmixed-method", r"\bqualitative and quantitative\b"]):
        labels.append("mixed_method")
    if _regex(text, [r"\bqualitative\b", r"\binterview study\b", r"\bfocus groups?\b", r"\bthematic analys"]):
        labels.append("qualitative")
    return ensure_serializable_label_list(labels)


def infer_weak_labels(input_text: str) -> WeakLabelResult:
    text = (input_text or "").strip()
    labels: dict[str, list[str] | str | None] = {
        "disease": None,
        "revised_population": [],
        "revised_topic": [],
        "revised_outcome": [],
        "revised_study_type": [],
        "revised_review_type": [],
        "other_diseases": [],
    }
    votes: dict[str, list[dict]] = {key: [] for key in labels}
    task_confidences: dict[str, float] = {key: 0.0 for key in labels}

    matched_diseases = []
    for label, needles in DISEASE_RULES.items():
        if _contains(text, needles):
            matched_diseases.append(label)
            votes["disease"].append({"label": label, "source": "keyword_rule", "needles": needles})
    if matched_diseases:
        labels["disease"] = matched_diseases[0]
        labels["other_diseases"] = ensure_serializable_label_list(matched_diseases[1:])
        task_confidences["disease"] = 0.92
        for label in labels["other_diseases"]:
            votes["other_diseases"].append({"label": label, "source": "keyword_rule"})
        if labels["other_diseases"]:
            task_confidences["other_diseases"] = 0.6

    inferred_groups = {
        "revised_population": _infer_population_labels(text),
        "revised_topic": _infer_topic_labels(text),
        "revised_outcome": _infer_outcome_labels(text),
        "revised_study_type": _infer_study_type_labels(text),
    }
    for task_name, collected in inferred_groups.items():
        for label in collected:
            votes[task_name].append({"label": label, "source": "context_rule"})
        labels[task_name] = collected
        if labels[task_name]:
            if task_name == "revised_population":
                scores = [POPULATION_CONFIDENCE.get(label, 0.5) for label in labels[task_name]]
            elif task_name == "revised_topic":
                scores = [TOPIC_CONFIDENCE.get(label, 0.5) for label in labels[task_name]]
            elif task_name == "revised_outcome":
                scores = [OUTCOME_CONFIDENCE.get(label, 0.5) for label in labels[task_name]]
            else:
                scores = [STUDY_TYPE_CONFIDENCE.get(label, 0.5) for label in labels[task_name]]
            task_confidences[task_name] = sum(scores) / len(scores)

    collected_review_types: list[str] = []
    for label, needles in REVIEW_TYPE_RULES.items():
        if _contains(text, needles):
            collected_review_types.append(label)
            votes["revised_review_type"].append({"label": label, "source": "keyword_rule", "needles": needles})
    labels["revised_review_type"] = ensure_serializable_label_list(collected_review_types)
    if labels["revised_review_type"]:
        scores = [REVIEW_TYPE_CONFIDENCE.get(label, 0.5) for label in labels["revised_review_type"]]
        task_confidences["revised_review_type"] = sum(scores) / len(scores)

    return WeakLabelResult(labels=labels, votes=votes, task_confidences=task_confidences)
