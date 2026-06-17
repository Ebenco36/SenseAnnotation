# SenseAnnotation Commands

All commands run from the repo root: `/Users/awotoroebenezer/Desktop/SenseAnnotation`

---

## 0. One-time setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 1. Validate & refresh the gold set

Validate a new annotation CSV before it enters the gold set.

```bash
python scripts/validate_annotation_csv.py \
  --annotations data/MyAnnotation.csv \
  --output-report outputs/eval/validation_report.json \
  --output-normalized-csv outputs/eval/annotation_normalized.csv
```

Merge validated annotations into the running gold JSONL:

```bash
python scripts/refresh_gold_dataset.py \
  --annotations data/MyAnnotation.csv \
  --texts /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/all_db_candidates_full.jsonl \
  --existing-gold /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl \
  --output /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl \
  --merge-strategy update
```

---

## 2. Generate weak labels

Run rule-based weak supervision over exported candidates (fast, no GPU):

```bash
python scripts/generate_weak_labels.py \
  --input  /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/all_db_candidates_full.jsonl \
  --output /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_weak5000_confident_v2.jsonl
```

---

## 3. Generate silver labels (LLM-assisted, optional)

Use Claude to generate silver labels for the full candidate pool. Resumes from a partial run.

```bash
python scripts/generate_silver_labels_llm.py \
  --candidates /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/all_db_candidates_full.jsonl \
  --texts      /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/document_backed_training_texts_400.csv \
  --output     /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_silver_gemma3.jsonl \
  --gold-examples /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl \
  --model claude-haiku-4-5
```

Without PDF texts (abstract-only fallback):

```bash
python scripts/generate_silver_labels_llm.py \
  --candidates /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/all_db_candidates_full.jsonl \
  --output     /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_silver_gemma3.jsonl \
  --gold-examples /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl
```

---

## 4. Train PubMedBERT (heterogeneous fine-tuned annotator)

Trains 7 tasks sequentially: disease, population, topic, outcome, study\_type, review\_type, other\_diseases.
Output is saved to `outputs/models/longformer_v1_<timestamp>/`.
Training log is written alongside the model.

```bash
bash scripts/launch_pubmedbert_training.sh
```

Override data directory if needed:

```bash
SENSE_DATA_DIR=/path/to/annotation_runs bash scripts/launch_pubmedbert_training.sh
```

Or call the Python script directly with full control:

```bash
python scripts/train_heterogeneous_finetuned_annotator.py \
  --gold-dataset   /tmp/combined_training.jsonl \
  --weak-dataset   /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_weak5000_confident_v2.jsonl \
  --output-model-dir outputs/models/longformer_v1_$(date +%Y%m%d_%H%M%S) \
  --backbone       microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --holdout-fraction 0.05 \
  --gold-repeats   1 \
  --epochs         3 \
  --batch-size     16 \
  --gradient-accumulation-steps 2 \
  --learning-rate  2e-5 \
  --max-length     512 \
  --min-weak-task-confidence 0.65 \
  --max-weak-examples-per-task 800 \
  --tasks disease revised_population revised_topic revised_outcome \
          revised_study_type revised_review_type other_diseases \
  2>&1 | tee outputs/models/training.log
```

Monitor training progress:

```bash
tail -f outputs/models/longformer_v1_*/training.log
```

---

## 5. Evaluate on gold set

Run after training completes. Pass F1 ≥ 0.70 to enable the model in production.

```bash
python scripts/evaluate_on_gold.py \
  --model-dir outputs/models/longformer_v1_<timestamp> \
  --gold      /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl \
  --output    outputs/eval/gold_eval_longformer_v1.json
```

Compare two models side-by-side:

```bash
python scripts/evaluate_on_gold.py \
  --model-dir outputs/models/longformer_v1_new \
  --compare   outputs/models/longformer_v1_old \
  --gold      /Users/awotoroebenezer/Desktop/SenseBackend/outputs/annotation_runs/annotation_gold_my50.jsonl \
  --output    outputs/eval/comparison.json
```

---

## 6. Run the service locally

VaxScope only (checkpoint auto-downloads from HuggingFace on first request):

```bash
bash run_service.sh
```

With PubMedBERT (after training passes eval):

```bash
bash run_service.sh --model-dir outputs/models/longformer_v1_<timestamp>
```

Service is available at `http://localhost:8001`.
Interactive API docs: `http://localhost:8001/docs`

---

## 7. Docker — build & run

**Production (build + run in one command):**

```bash
cd /Users/awotoroebenezer/Desktop/SenseAnnotation && docker compose --env-file docker.env.example up --build -d
```

Build only:

```bash
docker build -t sense-annotation:latest .
```

Run without rebuilding (image already exists):

```bash
docker compose --env-file docker.env.example up -d
```

Run with PubMedBERT enabled:

```bash
PUBMEDBERT_MODEL_DIR=outputs/models/longformer_v1_<timestamp> \
  docker compose --env-file docker.env.example up -d
```

Stop:

```bash
docker compose down
```

---

## 8. Enable PubMedBERT in the running container (post-eval)

After training passes F1 ≥ 0.70, update the model config via the API:

```bash
curl -X PUT http://localhost:8001/models/config/pubmedbert \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "pubmedbert",
    "display_name": "PubMedBERT",
    "description": "PubMedBERT fine-tuned on SenseAnnotation gold + weak labels.",
    "backbone": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "max_tokens": 512,
    "checkpoint_url": "hf://ebenco94/<repo>/bundle.pkl",
    "sha256": null,
    "enabled": true
  }'
```

Then restart the container so the new model is loaded at startup:

```bash
docker compose --env-file docker.env.example restart
```

---

## 9. Smoke-test the running service

Health check:

```bash
curl http://localhost:8001/health
```

List models:

```bash
curl http://localhost:8001/models | python3 -m json.tool
```

Annotate a paper (VaxScope):

```bash
curl -X POST http://localhost:8001/annotate \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vaxscope",
    "doi": "10.1002/jmv.26564",
    "title": "Efficacy and safety of COVID-19 vaccines: a systematic review",
    "abstract": "We searched PubMed and Cochrane for RCTs of COVID-19 vaccines. Eleven trials (246,506 participants). Vaccine efficacy 91.2%. mRNA vaccines 94.1%."
  }' | python3 -m json.tool
```

Annotate a paper (PubMedBERT, once enabled):

```bash
curl -X POST http://localhost:8001/annotate \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "pubmedbert",
    "doi": "10.1002/example",
    "title": "Influenza vaccine effectiveness in children",
    "abstract": "Systematic review of 12 RCTs across 8 countries. Children 2–17 years. VE 59% (95% CI 52–65%)."
  }' | python3 -m json.tool
```

---

## 10. Model Registry API (config store)

List all model configs:

```bash
curl http://localhost:8001/models/config | python3 -m json.tool
```

Update a model's checkpoint URL:

```bash
curl -X PUT http://localhost:8001/models/config/vaxscope \
  -H 'Content-Type: application/json' \
  -d '{"name":"vaxscope","display_name":"VaxScope","description":"Clinical-Longformer vaccine SR annotator","backbone":"yikuan8/Clinical-Longformer","max_tokens":2048,"checkpoint_url":"hf://ebenco94/vaxscope-checkpoint/vaxscope_pubmedbert_v1.pt","sha256":null,"enabled":true}'
```

Trigger checkpoint download (async — check status afterwards):

```bash
curl -X POST http://localhost:8001/models/vaxscope/pull
curl http://localhost:8001/models/vaxscope/pull/status | python3 -m json.tool
```

Evict cached checkpoint:

```bash
curl -X DELETE http://localhost:8001/models/vaxscope/cache
```

---

## 11. Upload a checkpoint to HuggingFace Hub

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj='outputs/models/longformer_v1_<timestamp>/bundle.pkl',
    path_in_repo='bundle.pkl',
    repo_id='ebenco94/<repo-name>',
    repo_type='model',
    commit_message='Upload PubMedBERT annotator checkpoint',
)
"
```

---

## Quick reference

| Goal | Command |
|---|---|
| Validate CSV | `python scripts/validate_annotation_csv.py` |
| Weak labels | `python scripts/generate_weak_labels.py` |
| Silver labels (LLM) | `python scripts/generate_silver_labels_llm.py` |
| Train | `bash scripts/launch_pubmedbert_training.sh` |
| Evaluate | `python scripts/evaluate_on_gold.py` |
| Run locally | `bash run_service.sh` |
| Build + run (production) | `docker compose --env-file docker.env.example up --build -d` |
| Build only | `docker build -t sense-annotation:latest .` |
| Run (no rebuild) | `docker compose --env-file docker.env.example up -d` |
| Health check | `curl http://localhost:8001/health` |
| List models | `curl http://localhost:8001/models` |
| Annotate | `curl -X POST http://localhost:8001/annotate` |
