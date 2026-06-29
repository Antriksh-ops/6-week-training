"""Generate a SYNTHETIC, privacy-safe student dataset (no real student records)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
N = 1200
attendance   = np.clip(rng.normal(78, 12, N), 40, 100)
study_hours  = np.clip(rng.gamma(3.0, 0.9, N), 0, 9)
sleep_hours  = np.clip(rng.normal(6.8, 1.1, N), 4, 9)
participation= np.clip(np.round(rng.normal(6, 2, N)), 1, 10)
parental     = rng.choice([0, 1, 2], N, p=[0.25, 0.5, 0.25])      # 0 low,1 medium,2 high
ability      = rng.normal(0, 1, N)                                  # hidden factor
previous     = np.clip(62 + 9*ability + 0.18*(attendance-78) + 1.8*(study_hours-2.7) + rng.normal(0, 6, N), 15, 100)
assignment   = np.clip(60 + 8*ability + 0.2*(attendance-78) + 2.0*(study_hours-2.7) + 1.2*(participation-6) + rng.normal(0, 7, N), 10, 100)
final = (0.35*previous + 0.20*assignment + 0.18*attendance + 2.2*study_hours + 0.9*participation
         + 1.0*(sleep_hours-6.8) + 1.5*parental + 4.5*ability + rng.normal(0, 4.5, N))
final = np.clip(final + 2, 0, 100)
cat = np.where(final < 50, "At-Risk", np.where(final < 70, "Average", "High"))
df = pd.DataFrame(dict(attendance=attendance.round(1), study_hours=study_hours.round(1),
    previous_marks=previous.round(1), assignment_score=assignment.round(1), sleep_hours=sleep_hours.round(1),
    participation=participation.astype(int), parental_support=parental, final_marks=final.round(1), performance=cat))
df.to_csv("data/student_performance.csv", index=False)
print(df.shape); print(df.performance.value_counts()); print(df.describe().T.round(2))
