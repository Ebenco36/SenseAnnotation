from annotation_modeling.weak_supervision import infer_weak_labels


def test_infer_weak_labels_recovers_core_signals():
    text = (
        "Systematic review of COVID-19 and influenza vaccine safety in adults and healthcare workers. "
        "The review evaluates effectiveness and adverse events."
    )

    result = infer_weak_labels(text)

    assert result.labels["disease"] == "covid_19"
    assert "influenza" in result.labels["other_diseases"]
    assert "adults" in result.labels["revised_population"]
    assert "healthcare_workers" in result.labels["revised_population"]
    assert "safety" in result.labels["revised_topic"]
    assert "efficacy_effectiveness" in result.labels["revised_topic"]
    assert "systematic_review" in result.labels["revised_review_type"]


def test_infer_weak_labels_leaves_missing_fields_empty():
    result = infer_weak_labels("A generic document with no useful biomedical signal.")

    assert result.labels["disease"] is None
    assert result.labels["other_diseases"] == []
    assert result.labels["revised_population"] == []
    assert result.labels["revised_topic"] == []


def test_infer_weak_labels_avoids_generic_outcome_false_positives():
    text = (
        "A systematic review of adolescent vaccination in Africa discusses vaccine-preventable diseases and deaths, "
        "but focuses on knowledge, attitudes and practices toward vaccination."
    )

    result = infer_weak_labels(text)

    assert result.labels["revised_outcome"] == []
    assert "acceptance" in result.labels["revised_topic"]


def test_infer_weak_labels_recovers_contextual_structured_semantic_signals():
    text = (
        "A meta-analysis of parents accepting to vaccinate their children against COVID-19 found concerns about "
        "vaccine safety and effectiveness across low- and middle-income countries."
    )

    result = infer_weak_labels(text)

    assert "parents_caregivers" in result.labels["revised_population"]
    assert "children" in result.labels["revised_population"]
    assert "acceptance" in result.labels["revised_topic"]
    assert "safety" in result.labels["revised_topic"]
    assert "efficacy_effectiveness" in result.labels["revised_topic"]
    assert result.labels["revised_outcome"] == []
