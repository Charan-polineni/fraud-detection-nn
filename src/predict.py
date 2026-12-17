"""Score an example synthetic transaction with the local training artifact."""
import math
import joblib
import pandas as pd

from train import FEATURES


def score_transaction(artifact, transaction):
    if set(transaction) != set(FEATURES):
        raise ValueError("transaction must contain exactly the trained features")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
           for v in transaction.values()):
        raise ValueError("features must be finite, nonnegative numbers")
    if (type(transaction["hour"]) is not int or not 0 <= transaction["hour"] <= 23
            or type(transaction["transactions_last_24h"]) is not int
            or type(transaction["is_online"]) is not int
            or transaction["is_online"] not in (0, 1)):
        raise ValueError("invalid hour, transaction count or online flag")
    frame = pd.DataFrame([transaction], columns=artifact["features"])
    score = float(artifact["model"].predict_proba(frame)[0, 1])
    return {"model": artifact["model_name"], "score": score,
            "threshold": artifact["threshold"], "flag_for_review": score >= artifact["threshold"]}


def main():
    # joblib artifacts can execute code when loaded; use only our own local training output.
    artifact = joblib.load("models/fraud_model.joblib")
    transaction = {"amount": 950.0, "hour": 3, "distance_from_home_km": 400.0,
                   "transactions_last_24h": 9, "is_online": 1}
    result = score_transaction(artifact, transaction)
    print(f"Model: {result['model']}; uncalibrated fraud score: {result['score']:.3f}; "
          f"review threshold: {result['threshold']:.2f}")
    print("FLAG FOR HUMAN REVIEW" if result["flag_for_review"] else "No flag at this threshold")


if __name__ == "__main__":
    main()
