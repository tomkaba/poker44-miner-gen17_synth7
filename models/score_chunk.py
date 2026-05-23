#!/usr/bin/env python3
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

ARTIFACT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ARTIFACT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from export_benchmark_phase1_dataset import aggregate_chunk_features, compute_hand_features
from gen17_math_1_pf import apply_penalty, load_model as load_penalty_model, score_chunk_row as score_penalty_row
from gen17_math_1_pf_boost import apply_boost, load_model as load_boost_model, score_chunk_row as score_boost_row


CONFIG_PATH = ARTIFACT_DIR / "synth_manifest.json"


def load_config() -> Dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_model(_model_path: Path | None = None) -> Dict[str, object]:
    return load_config()


def _resolve_path(value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_chunk(payload: object) -> Sequence[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get("hands"), list):
            return payload["hands"]
        if isinstance(payload.get("chunk"), list):
            return payload["chunk"]
    raise ValueError("Unsupported payload format; expected a list of hands or object with 'hands'")


def compute_math_chunk_row(chunk: Sequence[dict]) -> Dict[str, float]:
    all_hand_features = []
    all_decision_records = []
    for hand_index, hand in enumerate(chunk):
        if not isinstance(hand, dict):
            continue
        hand_features, decision_records = compute_hand_features(hand, hand_index)
        all_hand_features.append(hand_features)
        all_decision_records.extend(decision_records)
    if not all_hand_features:
        raise ValueError("Chunk has no valid hands for math scoring")
    return aggregate_chunk_features(all_hand_features, all_decision_records)


def score_chunk_details(chunk: Sequence[dict], config: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    config = config or load_config()
    pre_dir = _resolve_path(config["pre_artifact_dir"])
    pre_module = _load_module("gen17_synth_pre_score", pre_dir / "score_chunk.py")
    pre_probability = float(pre_module.score_chunk(chunk))

    math_chunk_row = compute_math_chunk_row(chunk)
    adjusted = pre_probability
    result: Dict[str, object] = {
        "probability_bot_pre": pre_probability,
        "probability_bot": pre_probability,
        "chunk_hand_count": len(chunk),
        "components": {
            "pre_artifact": str(pre_dir),
        },
    }

    penalty_dir = config.get("penalty_artifact_dir")
    if penalty_dir:
        penalty_dir_path = _resolve_path(penalty_dir)
        penalty_model = load_penalty_model(penalty_dir_path / "model.json")
        penalty_info = score_penalty_row(math_chunk_row, penalty_model)
        penalty_weight = float(config.get("penalty_weight") or penalty_model.get("recommended_penalty_weight", 1.0))
        adjusted = apply_penalty(adjusted, float(penalty_info["gen17_math_1_pf_penalty"]), penalty_weight)
        result.update(penalty_info)
        result["probability_after_penalty"] = adjusted
        result["components"]["penalty_artifact"] = str(penalty_dir_path)
        result["components"]["penalty_weight"] = penalty_weight

    boost_dir = config.get("boost_artifact_dir")
    if boost_dir:
        boost_dir_path = _resolve_path(boost_dir)
        boost_model = load_boost_model(boost_dir_path / "model.json")
        boost_info = score_boost_row(math_chunk_row, boost_model)
        boost_weight = float(config.get("boost_weight") or boost_model.get("recommended_boost_weight", 0.25))
        adjusted = apply_boost(adjusted, float(boost_info["gen17_math_1_pf_boost"]), boost_weight)
        result.update(boost_info)
        result["probability_after_boost"] = adjusted
        result["components"]["boost_artifact"] = str(boost_dir_path)
        result["components"]["boost_weight"] = boost_weight

    result["probability_bot"] = adjusted
    result["synth_name"] = str(config.get("artifact_name") or ARTIFACT_DIR.name)
    return result


def score_chunk(chunk: Sequence[dict], model: Optional[Dict[str, object]] = None) -> float:
    return float(score_chunk_details(chunk, config=model or load_config())["probability_bot"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a chunk with a synthesized gen17 pre+math artifact")
    parser.add_argument("input", type=Path, help="JSON file containing a chunk payload")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    chunk = _extract_chunk(payload)
    print(json.dumps(score_chunk_details(chunk), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
