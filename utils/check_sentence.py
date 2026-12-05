
"""
Interactive Swedish Grammaticality Checker.

Enter a Swedish sentence and receive a grammaticality
score between 0 and 1 using the trained SuperLim model.
"""

from pathlib import Path
import tempfile
import json

from predict.predict_scala import predict

ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = ROOT_DIR / "svr.joblib_scala"


def check_sentence(sentence):
    """Predict the grammaticality score of one sentence."""

    if not sentence.strip():
        raise ValueError("Please enter a sentence.")

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        input_file = temp_dir / "input.jsonl"
        output_file = temp_dir / "output.jsonl"

        # Create prediction input.
        with open(input_file, "w", encoding="utf-8") as file:
            file.write(json.dumps({
                "id": "1",
                "text": sentence
            }, ensure_ascii=False) + "\n")

        # Reuse the existing prediction pipeline.
        predict(
            input_path=input_file,
            output_path=output_file,
            model_path=MODEL_PATH,
            batch_size=1
        )

        # Read the predicted score.
        with open(output_file, "r", encoding="utf-8") as file:
            result = json.loads(file.readline())

    return result["score"]


def main():

    print("=" * 50)
    print("SWEDISH GRAMMATICALITY CHECKER")
    print("=" * 50)

    print("Enter a sentence or type 'exit' to quit.")

    while True:

        sentence = input("\nSentence: ").strip()

        if sentence.lower() in ("exit", "quit"):
            break

        if not sentence:
            continue

        try:
            score = check_sentence(sentence)

            print(f"\nGrammaticality score: {score:.4f}")
            print(f"Percentage: {score * 100:.2f}%")

        except Exception as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
