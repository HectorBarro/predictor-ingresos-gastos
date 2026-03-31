from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def run_inference(model_path: Path, input_path: Path, output_path: Path) -> None:
    model = joblib.load(model_path)
    data = pd.read_csv(input_path)
    predictions = model.predict(data)

    out = data.copy()
    out["prediction"] = predictions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model inference")
    parser.add_argument("--model", required=True, help="Trained model path")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", default="datos/processed/predictions.csv", help="Output CSV path")
    args = parser.parse_args()

    run_inference(Path(args.model), Path(args.input), Path(args.output))
    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
