# Annotation Modeling Workspace

This folder is intentionally separated from the application.

Its purpose is to support:

- dataset design
- label ontology management
- domain-adaptive pretraining
- supervised fine-tuning
- evaluation
- ablation studies
- publication-oriented experimentation

It should not import application services or depend on the backend runtime. The only acceptable connection to the application is through exported data files.

## Why this is separate

The application and the modeling work solve different problems.

- The application must stay stable, operational, and maintainable.
- The modeling work must stay reproducible, testable, and experimentally honest.

Mixing them would weaken both.

## Current assessment

`MyAnnotation.csv` is a good start, but it is not enough to justify a publishable fine-tuned model by itself.

The main issues are:

- only `50` annotated rows are currently available
- the target is not one task; it is a bundle of tasks
- several label fields are multi-label
- some ontologies are still inconsistent
  - for example `vaccine-preventable diseases` vs `vaccine_preventable_diseases`
  - and `human_papillomavirus` vs `human_papillomavirus_hpv`
- fields such as `NA` are placeholders, not valid scientific labels

That means the correct path is:

1. clean the label ontology
2. join annotations to text inputs such as title and abstract
3. build rule-based and multi-task baselines
4. expand the gold annotation set
5. only then fine-tune a publishable model

At this point, gold-set expansion should not be done blindly.

The current evidence supports:

- `OGMRA-WS` as the default semantic production model
- a selective fine-tuned route only for `revised_outcome`

It does not support:

- a general transformer switch
- routing `revised_population`, `revised_topic`, or `revised_study_type` away from `OGMRA-WS`
- strong publication claims from the current `50`-record gold set alone

## Proposed research direction

The method proposed in this workspace is:

**Ontology-Grounded Multi-Task Review Annotator with Weak Supervision (OGMRA-WS)**

The implemented method now has five parts:

1. ontology normalization
2. weak supervision over exported review text
3. question-guided extraction for structured fields
4. domain-adaptive pretraining on unlabeled review text
5. multi-task fine-tuning for canonical annotation fields

The current implemented scope is deliberately split:

- semantic tasks:
  - `disease`
  - `revised_population`
  - `revised_topic`
  - `revised_outcome`
  - `revised_study_type`
  - `revised_review_type`
  - `other_diseases`
- structured extraction tasks:
  - `num_studies`
  - `num_participants`
  - `date_of_last_lit`

That separation is not stylistic. It is methodologically necessary. The semantic tasks are suitable for learned multi-task prediction. The structured fields are currently handled by rule-first extraction and normalization.
The current extraction layer is question-guided: each structured field is treated as a constrained answer-selection problem over evidence-bearing sentences, then normalized into canonical output form.

The current production-facing implementation is a **heterogeneous review annotator**:

- semantic component:
  - OGMRA-WS for disease, population, topic, outcome, study type, review type, and auxiliary diseases
- extraction component:
  - question-guided structured extraction for study count, participant count, and last-search date

The prediction artifact now carries per-task provenance, task-group membership, and component source instead of pretending every field came from one model.

The method is only interesting if we evaluate it properly against strong baselines and show that it improves annotation quality in a real, structured evidence-review setting.

## Production boundary

This workspace is also the place where the annotation-system architecture should be defined before production implementation.

See:

- `docs/PRODUCTION_ARCHITECTURE.md`

The production rule is simple:

- `all_db` remains the canonical paper table
- model predictions live in separate annotation tables
- the application consumes a joined serving layer, not overwritten paper rows

## Folder structure

```text
annotation_modeling/
  configs/
  data/
  docs/
  scripts/
  src/
```

## What each part is for

- `configs/`
  - task schema and experiment definitions
- `data/`
  - externalized data contracts and expected file formats
- `docs/`
  - method notes, evaluation plan, and research framing
- `scripts/`
  - data profiling and dataset preparation utilities
- `src/`
  - reusable modeling code

## Immediate next steps

1. Run the annotation profile script.
2. Export a text dataset from the application with:
   - `doi`
   - `title`
   - `abstract`
   - optional metadata such as `journal` and `year`
3. Join that text dataset with `MyAnnotation.csv`.
4. Freeze the first version of the label ontology.
5. Build baseline experiments before any fine-tuning claims are made.

## Production bridge

The application and the modeling workspace communicate by file contract, not imports.

Flow:

1. the application exports candidate papers as JSONL
2. the modeling workspace reads that file and produces prediction JSONL
3. the application imports the prediction file into annotation tables

See:

- `docs/INFERENCE_CONTRACT.md`

Baseline example:

```bash
python annotation_modeling/scripts/predict_candidates_baseline.py \
  --input /path/to/annotation_candidates.jsonl \
  --output /path/to/annotation_predictions.jsonl
```

## Real modeling pipeline

The first serious pipeline in this workspace now has three explicit stages:

1. weak supervision over exported candidates
2. baseline supervised training on gold JSONL
3. contract-compliant prediction generation

Generate weak labels:

```bash
python annotation_modeling/scripts/generate_weak_labels.py \
  --input /path/to/annotation_candidates.jsonl \
  --output /path/to/annotation_candidates_weak.jsonl
```

Train the first multitask baseline:

```bash
python annotation_modeling/scripts/train_multitask_baseline.py \
  --dataset /path/to/multitask_dataset.jsonl \
  --output-model /path/to/baseline_multitask.pkl
```

Generate prediction artifacts for import into the application:

```bash
python annotation_modeling/scripts/predict_multitask_baseline.py \
  --model /path/to/baseline_multitask.pkl \
  --candidates /path/to/annotation_candidates.jsonl \
  --output /path/to/annotation_predictions.jsonl
```

This is still a baseline, not the final publishable model. The point is to establish:

- a real train/evaluate/predict loop
- a clean contract with the application
- a path to replace weak heuristics with the stronger OGMRA-WS method

## Fine-tuned semantic benchmark

The fine-tuned path is evaluated separately from the structured extraction tasks.

That separation is necessary. The semantic prediction problem and the structured extraction problem are not methodologically comparable, so they should not be merged into one benchmark claim.

Run repeated-split semantic benchmarking with the cached pretrained backbone:

```bash
python annotation_modeling/scripts/evaluate_finetuned_semantic_repeated_splits.py \
  --gold-dataset /path/to/annotation_gold.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --output /path/to/repeated_split_eval_finetuned.json \
  --repeats 5 \
  --gold-repeats 5 \
  --backbone microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 1 \
  --batch-size 2 \
  --max-length 256 \
  --max-steps 1 \
  --local-files-only
```

This benchmark compares:

- plain baseline
- OGMRA-WS classical semantic model
- fine-tuned semantic model

If the fine-tuned model does not beat OGMRA-WS under the same split protocol, it does not earn a stronger claim.

## Gold-set expansion workflow

The next bottleneck is evidence quantity, not more architecture.

Use the prioritization queue to select the next annotation batch for the weakest semantic tasks:

```bash
python annotation_modeling/scripts/prepare_annotation_priority_queue.py \
  --gold-dataset /path/to/annotation_gold.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --output-json /path/to/annotation_priority_queue.json \
  --output-csv /path/to/annotation_priority_queue.csv \
  --limit 100
```

If prediction artifacts are available, include disagreement signals as well:

```bash
python annotation_modeling/scripts/prepare_annotation_priority_queue.py \
  --gold-dataset /path/to/annotation_gold.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --ogmra-predictions /path/to/ogmra_predictions.jsonl \
  --alternate-predictions /path/to/selective_hybrid_predictions.jsonl \
  --output-json /path/to/annotation_priority_queue.json \
  --output-csv /path/to/annotation_priority_queue.csv \
  --limit 100
```

This queue prioritizes:

- underrepresented labels in the current gold set
- the weakest semantic tasks
- informative uncertainty
- model disagreement when available

## OGMRA-WS pipeline

The stronger implemented method in this workspace is now:

1. export unlabeled candidates from the application
2. generate weak labels over the larger unlabeled pool
3. train a gold-plus-weak multitask model
4. project predictions back onto the ontology
5. write contract-compliant prediction JSONL for the application

Train OGMRA-WS:

```bash
python annotation_modeling/scripts/train_ogmra_ws.py \
  --gold-dataset /path/to/multitask_dataset.jsonl \
  --weak-dataset /path/to/annotation_candidates_weak.jsonl \
  --output-model /path/to/ogmra_ws.pkl
```

Generate OGMRA-WS prediction artifacts:

```bash
python annotation_modeling/scripts/predict_ogmra_ws.py \
  --model /path/to/ogmra_ws.pkl \
  --candidates /path/to/annotation_candidates.jsonl \
  --output /path/to/annotation_predictions.jsonl
```

## Heterogeneous production annotator

The production-oriented path is now explicit:

```bash
python annotation_modeling/scripts/train_heterogeneous_annotator.py \
  --gold-dataset /path/to/multitask_dataset.jsonl \
  --weak-dataset /path/to/annotation_candidates_weak.jsonl \
  --output-model /path/to/heterogeneous_review_annotator.pkl
```

```bash
python annotation_modeling/scripts/predict_heterogeneous_annotator.py \
  --model /path/to/heterogeneous_review_annotator.pkl \
  --candidates /path/to/annotation_candidates.jsonl \
  --output /path/to/annotation_predictions.jsonl
```

This artifact is the correct production boundary because it preserves:

- separate task families
- per-task provenance
- grouped evaluation
- a clean import contract with the application

## Fine-tuned semantic component

The workspace now also includes a separate transformer fine-tuning path for the semantic tasks:

```bash
python annotation_modeling/scripts/train_finetuned_semantic.py \
  --gold-dataset /path/to/multitask_dataset.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --output-model-dir /path/to/fine_tuned_semantic \
  --backbone microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
```

```bash
python annotation_modeling/scripts/train_heterogeneous_finetuned_annotator.py \
  --gold-dataset /path/to/multitask_dataset.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --output-model-dir /path/to/heterogeneous_finetuned_annotator \
  --backbone microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
```

This semantic path is adapter-based by default. That is a production decision, not a cosmetic one:

- full per-task transformer checkpoints were wasteful and hit storage limits
- LoRA adapters keep the semantic component deployable
- the extractor remains separate, so the overall artifact is still heterogeneous

## Current evidence

The current real-data experiment is technically real, but only part of it is scientifically strong.

- `50` annotated DOI rows were supplied
- `50/50` are now matched to papers in `all_db`
- repeated-split evaluation has been run over the corrected `50`-row gold set

On the semantic tasks, OGMRA-WS is consistently better than the plain baseline:

- `disease` accuracy
  - baseline mean: `0.627`
  - OGMRA-WS mean: `0.638`
- `revised_population` micro-F1
  - baseline mean: `0.099`
  - OGMRA-WS mean: `0.377`
- `revised_topic` micro-F1
  - baseline mean: `0.053`
  - OGMRA-WS mean: `0.504`
- `revised_outcome` micro-F1
  - baseline mean: `0.442`
  - OGMRA-WS mean: `0.634`
- `revised_study_type` micro-F1
  - baseline mean: `0.000`
  - OGMRA-WS mean: `0.404`
- `revised_review_type` micro-F1
  - baseline mean: `0.762`
  - OGMRA-WS mean: `0.961`

For `other_diseases`, the current signal is weaker:

- baseline micro-F1 mean: `0.000`
- OGMRA-WS mean: `0.310`
- but only `5` repeated splits produced a valid score

That means the auxiliary disease tagging task is not yet stable enough to claim robust performance.

The structured extraction tasks improved after replacing the first-pass regex layer with question-guided evidence selection, but they are still weak:

- `num_studies` exact match:
  - baseline mean: `0.292`
  - OGMRA-WS mean: `0.294`
- `num_participants` exact match:
  - baseline mean: `0.433`
  - OGMRA-WS mean: `0.413`
- `date_of_last_lit` exact match:
  - baseline mean: `0.208`
  - OGMRA-WS mean: `0.245`

These fields are therefore not ready for strong claims. The current extraction layer is functional enough to be part of the system, but not accurate enough to be presented as a solved problem.

The correct conclusion is:

- the semantic weak-supervision architecture is promising
- the structured extraction layer still needs substantive improvement
- the evidence base is still too small for strong publication claims about general robustness

## Production boundary

The backend import path now enforces explicit production profiles for annotation artifacts.

Current defensible profiles:

- `ogmra_default`
  - no transformer-routed semantic tasks
- `selective_hybrid_outcome_only`
  - only `revised_outcome` may route through the fine-tuned semantic component
  - all other semantic tasks must remain on `OGMRA-WS`

This is deliberate. The current evidence does not justify a broader transformer handoff.

A bounded real-data smoke run has also been completed for the fine-tuned semantic production path using the locally cached PubMedBERT backbone. That smoke artifact verifies that the transformer-based training, saving, loading, and prediction contracts work end to end, but it is not a scientific performance result.

## Useful commands

Profile the current annotations:

```bash
python annotation_modeling/scripts/profile_annotations.py \
  --annotations /Users/awotoroebenezer/Desktop/SenseBackend/MyAnnotation.csv \
  --output /Users/awotoroebenezer/Desktop/SenseBackend/annotation_modeling/data/annotation_profile.json
```

Prepare a trainable multi-task dataset after exporting text:

```bash
python annotation_modeling/scripts/prepare_multitask_dataset.py \
  --annotations /Users/awotoroebenezer/Desktop/SenseBackend/MyAnnotation.csv \
  --texts /path/to/paper_texts.csv \
  --text-mode hybrid_review_focused \
  --max-input-chars 2500 \
  --max-evidence-snippets 8 \
  --output /Users/awotoroebenezer/Desktop/SenseBackend/annotation_modeling/data/multitask_dataset.jsonl
```

The text mode matters. `title_abstract` is a baseline. `hybrid_review_focused` is the defensible document-backed setting when the text export includes resolved PDF text. It keeps title/abstract and pulls the most evidence-dense snippets from the full document instead of dumping raw PDF text into the model and hoping truncation behaves.

Validate a newly annotated CSV before it enters the gold set:

```bash
python annotation_modeling/scripts/validate_annotation_csv.py \
  --annotations /path/to/new_annotations.csv \
  --output-report /path/to/annotation_validation_report.json \
  --output-normalized-csv /path/to/new_annotations_normalized.csv
```

Refresh the gold JSONL after a new annotation round:

```bash
python annotation_modeling/scripts/refresh_gold_dataset.py \
  --annotations /path/to/new_annotations.csv \
  --texts /path/to/paper_texts.csv \
  --existing-gold /path/to/annotation_gold.jsonl \
  --output-gold /path/to/annotation_gold_updated.jsonl \
  --output-report /path/to/gold_refresh_report.json \
  --text-mode hybrid_review_focused \
  --max-input-chars 2500 \
  --max-evidence-snippets 8 \
  --output-normalized-csv /path/to/new_annotations_normalized.csv
```

This is not optional bookkeeping. Without schema validation and a controlled gold refresh step, the next 400 labels can easily introduce ontology drift, duplicate DOI collisions, and structured-field noise that weakens the model instead of improving it.

Analyze whether the labeled tasks are already supported by the abstract or require document-backed text:

```bash
python annotation_modeling/scripts/analyze_text_source_coverage.py \
  --annotations /path/to/new_annotations.csv \
  --texts /path/to/paper_texts.csv \
  --output-report /path/to/text_source_analysis_report.json \
  --output-rows-csv /path/to/text_source_analysis_rows.csv
```

This report is intentionally conservative. Structured extraction support is measured directly with the extractor on abstract-only versus hybrid document-backed text. Semantic support uses the weak-supervision rules as a transparent heuristic, so it is useful for sufficiency analysis but should not be misreported as a final model-performance result.

Build the defensible production bundle after the gold set is refreshed:

```bash
python annotation_modeling/scripts/build_production_model_bundle.py \
  --gold-dataset /path/to/annotation_gold_expanded.jsonl \
  --weak-dataset /path/to/annotation_weak.jsonl \
  --output-dir /path/to/production_bundle \
  --local-files-only \
  --max-weak-to-gold-ratio 2.0 \
  --max-weak-examples-per-task 200 \
  --min-weak-task-confidence 0.75
```

This packages exactly the profiles the current evidence supports:

- `ogmra_default`
- `selective_hybrid_outcome_only`

It does not package a general transformer handoff, because that claim is still not justified.

Single-command post-annotation pipeline:

```bash
python annotation_modeling/scripts/run_annotation_refresh_pipeline.py \
  --annotations /path/to/annotated_400.csv \
  --texts /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/document_backed_training_texts_400.csv \
  --existing-gold /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_50.jsonl \
  --weak-dataset /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_weak5000_confident_v2.jsonl \
  --output-root /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_refresh_run_400 \
  --text-mode hybrid_review_focused \
  --max-input-chars 2500 \
  --max-evidence-snippets 8 \
  --local-files-only \
  --max-weak-to-gold-ratio 2.0 \
  --max-weak-examples-per-task 200 \
  --min-weak-task-confidence 0.75
```

This pipeline now does the full correct sequence:

1. validate the annotation CSV
2. normalize the rows
3. fail fast on schema problems or duplicate DOIs
4. refresh the gold JSONL
5. analyze abstract versus document-backed sufficiency by task
6. fail fast on missing training-text matches by default
7. build the currently defensible production bundle

That is the correct architecture. Anything looser would make the retraining path fragile and hard to defend.

If you have document-backed text coverage, use it. A cache-backed export on the 400-record set already resolved `371/400` records to local PDFs, so there is no defensible reason to keep pretending the only available representation is title plus abstract.
