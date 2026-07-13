import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling import production_bundle


def test_build_production_model_bundle_writes_manifest(tmp_path: Path, monkeypatch):
    def fake_trainer(**kwargs):
        output_model_dir = Path(kwargs["output_model_dir"])
        output_model_dir.mkdir(parents=True, exist_ok=True)
        (output_model_dir / "bundle.pkl").write_text("hybrid", encoding="utf-8")
        return {
            "status": "success",
            "model_dir": str(output_model_dir),
            "trained_semantic_tasks": ["disease"],
        }

    monkeypatch.setattr(production_bundle, "train_heterogeneous_finetuned_annotator", fake_trainer)

    manifest = production_bundle.build_production_model_bundle(
        gold_dataset_path="/tmp/gold.jsonl",
        weak_dataset_path="/tmp/weak.jsonl",
        output_dir=tmp_path,
        tasks=["disease"],
        max_steps=1,
    )

    assert manifest["status"] == "success"
    assert manifest["bundle_type"] == "annotation_production_bundle_v2"
    assert manifest["model_dir"] == "finetuned_annotator"
    assert manifest["training_config"]["tasks"] == ["disease"]
    assert manifest["reports"]["training"]["trained_semantic_tasks"] == ["disease"]
    assert (tmp_path / "production_bundle_manifest.json").exists()
