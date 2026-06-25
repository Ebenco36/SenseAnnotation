from annotation_modeling.extraction import (
    extract_date_of_last_lit,
    extract_num_participants,
    extract_num_studies,
    normalize_date_of_last_lit,
    normalize_num_studies,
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


def test_hyphenated_word_number_studies_not_truncated_at_the_hyphen():
    # Regression: a digit-unaware character class used to capture only "two"
    # out of "forty-two" because the hyphen wasn't in the allowed char set.
    text = "We identified forty-two studies that met our inclusion criteria for this systematic review."
    assert extract_num_studies(text) == "42"


def test_word_number_participants_with_no_leading_digit():
    # Regression: participant patterns required the captured group to start
    # with a digit, so word-written counts never matched at all.
    text = "A total of one hundred and fifty participants were enrolled across all included trials."
    assert extract_num_participants(text) == "150"


def test_compound_word_number_normalization():
    assert normalize_num_studies("forty-two") == "42"
    assert normalize_num_studies("one hundred and fifty") == "150"
    assert normalize_num_studies("two thousand three hundred and ten") == "2310"
    assert normalize_num_studies("approximately 50") == "50"
    assert normalize_num_studies("about twelve") == "12"


def test_date_normalization_handles_iso_and_numeric_formats():
    assert normalize_date_of_last_lit("2020-05-15") == "2020-05-15"
    assert normalize_date_of_last_lit("15/05/2020") == "2020-05-15"
    assert normalize_date_of_last_lit("05/15/2020") == "2020-05-15"
    assert normalize_date_of_last_lit("Spring 2020") == "2020-05"
    assert normalize_date_of_last_lit("Q3 2020") == "2020-09"


def test_abbreviated_month_with_period_is_not_split_into_two_sentences():
    # Regression: sentence-splitting treated "Jan." as an end-of-sentence
    # period, separating the month from its year into two segments so the
    # date pattern could never match either half.
    text = "The last literature search was performed in Jan. 2020."
    assert extract_date_of_last_lit(text) == "2020-01"


def test_numeric_slash_date_is_located_in_running_text():
    # Regression: the search regex never looked for numeric slash dates at
    # all, even though the normalizer could parse one if handed it directly.
    text = "We searched the databases from inception until 15/05/2020."
    assert extract_date_of_last_lit(text) == "2020-05-15"


def test_date_extraction_handles_publication_window_database_sentence():
    text = (
        "Methods: Studies published between January 2000 and December 2021 and "
        "archived in MEDLINE, Google Scholar, Scopus, ProQuest, and Science Direct "
        "were included. Quantitative, observational (i.e., cohort, case-control, "
        "cross-sectional, and ecological) and experimental studies were eligible."
    )
    assert extract_date_of_last_lit(text) == "2021-12"


def test_date_extraction_prefers_terminal_date_in_range_variants():
    assert extract_date_of_last_lit("Eligible articles were published from Jan. 2000 to Dec. 2021.") == "2021-12"
    assert extract_date_of_last_lit("Records were searched in PubMed between 2000 and 2021.") == "2021"
    assert extract_date_of_last_lit("The database coverage window was March 2014–June 2020.") == "2020-06"


def test_date_extraction_ignores_study_conduct_period_not_a_literature_search():
    # Regression: "between"/"from" were generic enough anchors on their own
    # that a date range describing when the REVIEW ITSELF was carried out
    # (registration/conduct period — a completely different concept from
    # when the literature was searched) wrongly satisfied the anchor gate
    # and got extracted as if it were the literature search date.
    text = (
        "This is a systematic review (SR) performed in accordance with the "
        "Preferred Reporting Items for Systematic reviews and Meta-Analyses "
        "(PRISMA) checklist (16-18). The study protocol for this systematic "
        "review was registered in the PROSPERO International Prospective "
        "Registry of Systematic Reviews (registration number CRD42022334173). "
        "The study was carried out between September 2022 and April 2023."
    )
    assert extract_date_of_last_lit(text) is None

    # Same paragraph shape, but now with a genuine literature-search sentence
    # present too — the real search date must still be found correctly.
    text_with_real_search_date = text + (
        " We searched MEDLINE and Embase from inception to June 2023."
    )
    assert extract_date_of_last_lit(text_with_real_search_date) == "2023-06"


def test_word_number_capture_does_not_swallow_preceding_prose():
    # Regression: broadening the participant/study capture group to
    # [A-Za-z0-9,\s-]+? (to allow word-numbers) had no anchor stopping it
    # from matching backward into the whole sentence — "comprising a total
    # of one hundred and fifty participants" captured "We identified
    # forty-two studies ... comprising a total of one hundred and fifty"
    # as a single (unparseable) blob. A bounded number-word pattern fixes
    # this since "comprising"/"a"/"total"/"of" simply aren't number-words.
    text = (
        "We identified forty-two studies that met our inclusion criteria, "
        "comprising a total of one hundred and fifty participants."
    )
    assert extract_num_studies(text) == "42"
    assert extract_num_participants(text) == "150"
