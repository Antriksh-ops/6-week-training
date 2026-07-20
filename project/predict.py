"""Command-line prediction using the saved models."""
import json, joblib, pandas as pd
meta = json.load(open("models/meta.json")); clf = joblib.load("models/classifier.pkl"); reg = joblib.load("models/regressor.pkl")
def predict(attendance, study_hours, previous_marks, assignment_score, sleep_hours, participation, parental_support):
    row = pd.DataFrame([[attendance, study_hours, previous_marks, assignment_score, sleep_hours, participation, parental_support]], columns=meta["features"])
    probs = clf.predict_proba(row)[0]
    return meta["classes"][int(probs.argmax())], float(reg.predict(row)[0]), {c: round(float(p), 3) for c, p in zip(meta["classes"], probs)}
if __name__ == "__main__":
    print("Student Performance Prediction (estimates only - not for grading)")
    vals = [float(input(f"{f}: ")) for f in meta["features"]]
    c, m, p = predict(*vals); print(f"Predicted category: {c}\nEstimated final marks: {m:.1f}\nProbabilities: {p}")
