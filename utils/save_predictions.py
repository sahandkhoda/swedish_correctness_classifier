
import json
from pathlib import Path


def save_predictions(
    output_path,
    predictions,
    predicted_labels,
    rows
):
    """
    Save predictions in JSONL format.

    Preserve original IDs when available.
    Otherwise, generate IDs from the original row order.

    Parameters
    ----------
    output_path : str or Path
        Destination path for the prediction file.

    predictions : list or np.ndarray
        Predicted grammaticality scores.

    predicted_labels : list or np.ndarray
        Predicted grammaticality labels.

    rows : list
        Original dataset rows.
    """

    output_path = Path(output_path)

    # Create the directory if necessary.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write one prediction record per line.
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for index, (row, score, label) in enumerate(
            zip(rows, predictions, predicted_labels)
        ):

            # Preserve the original ID when available.
            # Otherwise, generate an ID from the row index.
            id = row.get("id", str(index))

            result = {
                "id": str(id),
                "score": float(score),
                "predicted_label": str(label)
            }

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )