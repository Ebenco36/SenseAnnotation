import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.production_bundle import build_production_model_bundle


def test_build_production_model_bundle_writes_manifest(tmp_path: Path):
    def fake_ogmra_trainer(**kwargs):
        output_model_path = Path(kwargs["output_model_path"])
        output_model_path.write_text("ogmra", encoding="utf-8")
        return {"status": "success", "model_path": str(output_model_path), "trained_semantic_tasks": ["disease"]}

    def fake_hybrid_trainer(**kwargs):
        output_model_dir = Path(kwargs["output_model_dir"])
        output_model_dir.mkdir(parents=True, exist_ok=True)
        (output_model_dir / "bundle.pkl").write_text("hybrid", encoding="utf-8")
        return {
            "status": "success",
            "model_dir": str(output_model_dir),
            "routed_tasks": ["revised_outcome"],
        }

    manifest = build_production_model_bundle(
        gold_dataset_path="/tmp/gold.jsonl",
        weak_dataset_path="/tmp/weak.jsonl",
        output_dir=tmp_path,
        ogmra_trainer=fake_ogmra_trainer,
        selective_hybrid_trainer=fake_hybrid_trainer,
    )

    assert manifest["status"] == "success"
    assert manifest["recommended_profile"] == "ogmra_default"
    assert manifest["allowed_profiles"]["selective_hybrid_outcome_only"]["routed_tasks"] == ["revised_outcome"]
    assert manifest["allowed_profiles"]["ogmra_default"]["artifact_path"] == "heterogeneous_ogmra_production.pkl"
    assert (
        manifest["allowed_profiles"]["selective_hybrid_outcome_only"]["artifact_path"]
        == "heterogeneous_selective_hybrid_outcome_only"
    )
    assert (tmp_path / "production_bundle_manifest.json").exists()
