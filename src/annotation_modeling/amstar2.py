from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any


CANONICAL_ITEM_LABELS = {
    1: "Item 1 - PICO Components Present",
    2: "Item 2 - Protocol / PROSPERO",
    3: "Item 3 - Study Design Explanation",
    4: "Item 4 - Comprehensive Literature Search",
    5: "Item 5 - Study Selection in Duplicate",
    6: "Item 6 - Duplicate Data Extraction",
    7: "Item 7 - Excluded Studies List",
    8: "Item 8 - Included Studies Description",
    9: "Item 9 - RoB Assessment Technique",
    10: "Item 10 - Funding Sources Reported",
    11: "Item 11 - Statistical Combination Methods",
    12: "Item 12 - RoB Impact on Findings",
    13: "Item 13 - RoB in Discussion",
    14: "Item 14 - Heterogeneity Explained",
    15: "Item 15 - Publication Bias Investigation",
    16: "Item 16 - Conflict of Interest Disclosure",
}

CRITICAL_ITEMS = {2, 4, 7, 9, 11, 13, 15}


@dataclass(frozen=True)
class Amstar2Assessment:
    overall_rating: str
    items: dict[str, str]
    item4_details: dict[str, str]
    flaws: list[str]
    met: list[str]
    source: str = "sense_annotation_amstar2_rules"

    def to_payload(self) -> dict[str, Any]:
        return {
            "overall_rating": self.overall_rating,
            "items": self.items,
            "item4_details": self.item4_details,
            "flaws": self.flaws,
            "met": self.met,
            "source": self.source,
        }


def assess_amstar2(*, title: str = "", abstract: str = "", full_text: str | None = None, review_date: date | None = None) -> Amstar2Assessment:
    """Run the AMSTAR2 component.

    This is a deterministic production adapter. It follows the same output
    contract as the expert Streamlit demo: a sibling ``amstar2`` payload with
    ``overall_rating``, 16 item ratings, and Item 4 sub-checks.
    """
    text = "\n\n".join(part for part in [title, abstract, full_text or ""] if part).strip()
    lowered = text.lower()
    review_date = review_date or date.today()

    item4_rating, item4_details = _evaluate_item4(lowered, review_date=review_date)
    items = {
        CANONICAL_ITEM_LABELS[1]: _yes_no(_contains_any(lowered, PICO_P) and _contains_any(lowered, PICO_I) and _contains_any(lowered, PICO_C) and _contains_any(lowered, PICO_O)),
        CANONICAL_ITEM_LABELS[2]: _yes_no(bool(re.search(r"\bprospero\b", lowered)) and bool(re.search(r"\bcrd\d{6,}\b", lowered))),
        CANONICAL_ITEM_LABELS[3]: _yes_no(_contains_any(lowered, ["randomized controlled trial", "randomised controlled trial", " rct", "observational study", "cohort", "case-control", "cross-sectional", "test-negative"])),
        CANONICAL_ITEM_LABELS[4]: item4_rating,
        CANONICAL_ITEM_LABELS[5]: _yes_no(_contains_any(lowered, ["study selection in duplicate", "screened independently", "two reviewers independently screened", "independent study selection", "screened by two reviewers"])),
        CANONICAL_ITEM_LABELS[6]: _yes_no(_contains_any(lowered, ["data extraction in duplicate", "extracted in duplicate", "two reviewers independently extracted", "duplicate data extraction", "resolved by consensus"])),
        CANONICAL_ITEM_LABELS[7]: _yes_no(_contains_any(lowered, ["excluded studies", "list of excluded studies", "excluded with reasons", "reasons for exclusion", "prisma"])),
        CANONICAL_ITEM_LABELS[8]: _yes_no(_contains_any(lowered, ["characteristics of included studies", "study characteristics", "table 1", "included studies described", "description of included studies"])),
        CANONICAL_ITEM_LABELS[9]: _yes_no(_contains_any(lowered, ["risk of bias", "cochrane risk-of-bias", "rob 2", "robins-i", "newcastle-ottawa", "mcmaster", "mmat"])),
        CANONICAL_ITEM_LABELS[10]: _yes_no(_contains_any(lowered, ["funding sources", "source of funding", "funded by", "financial support"])),
        CANONICAL_ITEM_LABELS[11]: _evaluate_statistical_combination(lowered),
        CANONICAL_ITEM_LABELS[12]: _yes_no(_contains_any(lowered, ["risk of bias impact", "sensitivity analysis", "subgroup analysis", "quality of evidence", "certainty of evidence"])),
        CANONICAL_ITEM_LABELS[13]: _yes_no(_contains_any(lowered, ["risk of bias"]) and _contains_any(lowered, ["discussion", "limitations", "interpretation", "caution"])),
        CANONICAL_ITEM_LABELS[14]: _yes_no(_contains_any(lowered, ["heterogeneity", "i2", "i²", "subgroup analysis", "meta-regression"])),
        CANONICAL_ITEM_LABELS[15]: _yes_no(_contains_any(lowered, ["publication bias", "funnel plot", "egger", "begg"])),
        CANONICAL_ITEM_LABELS[16]: _yes_no(_contains_any(lowered, ["conflict of interest", "competing interests", "declaration of interest", "no competing interests"])),
    }
    flaws = [label for label, value in items.items() if value == "No"]
    met = [label for label, value in items.items() if value in {"Yes", "Partial Yes"}]
    overall_rating = _overall_rating(items)
    return Amstar2Assessment(
        overall_rating=overall_rating,
        items=items,
        item4_details=item4_details,
        flaws=flaws,
        met=met,
    )


PICO_P = ["population", "patients", "participants", "children", "adults", "elderly", "adolescents", "infants", "pregnant women", "healthcare workers"]
PICO_I = ["intervention", "vaccine", "vaccination", "immunization", "immunisation", "treatment", "exposure"]
PICO_C = ["comparison", "control", "placebo", "standard care", "usual care", "no intervention"]
PICO_O = ["outcome", "mortality", "efficacy", "effectiveness", "incidence", "risk", "safety", "adverse", "infection"]


def _contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def _yes_no(condition: bool) -> str:
    return "Yes" if condition else "No"


def _evaluate_item4(text: str, *, review_date: date) -> tuple[str, dict[str, str]]:
    details = {
        "Did the authors search at least 2 databases?": _yes_no(sum(1 for db in ["medline", "embase", "cochrane", "pubmed", "scopus", "web of science", "proquest"] if db in text) >= 2),
        "Did the authors provide keyword and/or search strategy?": _yes_no(_contains_any(text, ["search strategy", "search terms", "keywords", "mesh", "search string", "search strategies"])),
        "Did they mention restrictions?": _yes_no(_contains_any(text, ["no language restrictions", "language restrictions", "restricted to", "no restrictions", "date restrictions"])),
        "Did they search reference lists/bibliographies?": _yes_no(_contains_any(text, ["reference lists", "bibliographies", "references of included studies", "citation tracking"])),
        "Did they search trial/study registries?": _yes_no(_contains_any(text, ["clinicaltrials.gov", "trial registr", "study registr", "central", "who ictrp"])),
        "Did they consult content experts?": _yes_no(_contains_any(text, ["expert", "experts", "content expert"])),
        "Did they conduct search within 24 months of completion?": _yes_no(_search_within_24_months(text, review_date=review_date)),
    }
    core = [
        details["Did the authors search at least 2 databases?"],
        details["Did the authors provide keyword and/or search strategy?"],
        details["Did they mention restrictions?"],
    ]
    extended = [value for key, value in details.items() if key not in {
        "Did the authors search at least 2 databases?",
        "Did the authors provide keyword and/or search strategy?",
        "Did they mention restrictions?",
    }]
    if all(value == "Yes" for value in core + extended):
        return "Yes", details
    if all(value == "Yes" for value in core):
        return "Partial Yes", details
    return "No", details


def _search_within_24_months(text: str, *, review_date: date) -> bool:
    years = [int(match) for match in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    if not years:
        return False
    latest_year = max(years)
    return 0 <= review_date.year - latest_year <= 2


def _evaluate_statistical_combination(text: str) -> str:
    if not _contains_any(text, ["meta-analysis", "meta analysis", "meta-analyses", "pooled", "forest plot"]):
        return "Not applicable"
    return _yes_no(_contains_any(text, ["random-effects", "fixed-effects", "heterogeneity", "i2", "i²", "sensitivity analysis"]))


def _overall_rating(items: dict[str, str]) -> str:
    critical_flaws = 0
    secondary_flaws = 0
    for item_number, label in CANONICAL_ITEM_LABELS.items():
        value = items.get(label)
        if value != "No":
            continue
        if item_number in CRITICAL_ITEMS:
            critical_flaws += 1
        else:
            secondary_flaws += 1
    if critical_flaws >= 2:
        return "Critically Low"
    if critical_flaws == 1:
        return "Low"
    if secondary_flaws >= 2:
        return "Moderate"
    return "High"
