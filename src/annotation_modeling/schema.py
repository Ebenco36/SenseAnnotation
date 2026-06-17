from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    task_type: str
    description: str


SEMANTIC_TASKS = [
    TaskSpec(
        name="disease",
        task_type="single_label_normalization",
        description="Predict the primary disease label for the evidence record.",
    ),
    TaskSpec(
        name="revised_population",
        task_type="multi_label_normalization",
        description="Predict canonical population labels.",
    ),
    TaskSpec(
        name="revised_topic",
        task_type="multi_label_normalization",
        description="Predict canonical topic labels.",
    ),
    TaskSpec(
        name="revised_outcome",
        task_type="multi_label_normalization",
        description="Predict canonical outcome labels.",
    ),
    TaskSpec(
        name="revised_study_type",
        task_type="multi_label_normalization",
        description="Predict canonical study-design labels.",
    ),
    TaskSpec(
        name="revised_review_type",
        task_type="multi_label_normalization",
        description="Predict canonical review-type labels.",
    ),
    TaskSpec(
        name="other_diseases",
        task_type="multi_label_auxiliary",
        description="Predict additional disease labels mentioned alongside the primary disease.",
    ),
]


EXTRACTION_TASKS = [
    TaskSpec(
        name="num_studies",
        task_type="structured_extraction",
        description="Extract the number of included studies from the review text.",
    ),
    TaskSpec(
        name="num_participants",
        task_type="structured_extraction",
        description="Extract the total number of participants from the review text.",
    ),
    TaskSpec(
        name="date_of_last_lit",
        task_type="structured_extraction",
        description="Extract the date of the last literature search.",
    ),
]


CORE_TASKS = SEMANTIC_TASKS + EXTRACTION_TASKS

PRIMARY_SEMANTIC_TASK_NAMES = {
    "disease",
    "revised_population",
    "revised_topic",
    "revised_outcome",
    "revised_study_type",
    "revised_review_type",
}

AUXILIARY_TASK_NAMES = {"other_diseases"}

EXTRACTION_TASK_NAMES = {task.name for task in EXTRACTION_TASKS}

TASK_GROUPS = {
    "semantic_primary": PRIMARY_SEMANTIC_TASK_NAMES,
    "semantic_auxiliary": AUXILIARY_TASK_NAMES,
    "structured_extraction": EXTRACTION_TASK_NAMES,
}
