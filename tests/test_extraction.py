from annotation_modeling.extraction import (
    extract_date_of_last_lit,
    extract_num_participants,
    extract_num_studies,
)


def test_question_guided_study_extraction_handles_real_patterns():
    text = (
        "Title: Predicting vaccine effectiveness against severe COVID-19 over time and against variants: a meta-analysis.\n\n"
        "Abstract: We performed a systematic search for studies reporting on protection against different SARS-CoV-2 clinical endpoints "
        "and extracted data from 15 studies."
    )
    assert extract_num_studies(text) == "15"


def test_question_guided_participant_extraction_handles_results_counts():
    text = (
        "RESULTS: The combined COVID-19 vaccine acceptance rate among the general population and healthcare workers "
        "(n = 1,581,562) was estimated at 62.79%."
    )
    assert extract_num_participants(text) == "1581562"


def test_question_guided_date_extraction_prefers_search_date():
    text = (
        "METHODS: We searched Medline and Embase databases from January 1, 2007, through September 29, 2021. "
        "Data were extracted and summarized in a narrative synthesis."
    )
    assert extract_date_of_last_lit(text) == "2021-09-29"


def test_question_guided_extraction_handles_combined_results_sentence():
    text = (
        "RESULTS: A total of 57 studies containing 275 cases of COVID-19 vaccine-associated myocarditis were catalogued. "
        "METHODS: We performed a systematic literature search on PUBMED and MEDLINE database from inception to December 5, 2021."
    )
    assert extract_num_studies(text) == "57"
    assert extract_num_participants(text) == "275"
    assert extract_date_of_last_lit(text) == "2021-12-05"
