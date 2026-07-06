"""Train and evaluate ML models; save metrics (results.json), figures and best models."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    classification_report, roc_curve, auc, mean_absolute_error, mean_squared_error, r2_score)
sns.set_theme(style="whitegrid"); plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
df = pd.read_csv("data/student_performance.csv")
FEATS = ["attendance","study_hours","previous_marks","assignment_score","sleep_hours","participation","parental_support"]
CLASSES = ["At-Risk","Average","High"]; cmap = {c:i for i,c in enumerate(CLASSES)}
X = df[FEATS]; y = df["performance"].map(cmap); yr = df["final_marks"]
Xtr, Xte, ytr, yte, yrtr, yrte = train_test_split(X, y, yr, test_size=0.2, stratify=y, random_state=42)
R = {"n_rows": len(df), "n_train": len(Xtr), "n_test": len(Xte), "class_counts": df.performance.value_counts().to_dict(),
     "train_class_counts": {CLASSES[k]:int(v) for k,v in ytr.value_counts().sort_index().items()},
     "test_class_counts": {CLASSES[k]:int(v) for k,v in yte.value_counts().sort_index().items()}}
def pipe(m): return Pipeline([("sc", StandardScaler()), ("m", m)])
models = {"Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
          "K-Nearest Neighbours": pipe(KNeighborsClassifier(n_neighbors=7)),
          "Naive Bayes": pipe(GaussianNB()),
          "Decision Tree": pipe(DecisionTreeClassifier(max_depth=6, random_state=42)),
          "SVM (RBF)": pipe(SVC(probability=True, random_state=42)),
          "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=42)),
          "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=42))}
skf = StratifiedKFold(5, shuffle=True, random_state=42)
cls = {}
for n, m in models.items():
    cv = cross_val_score(m, Xtr, ytr, cv=skf, scoring="accuracy")
    m.fit(Xtr, ytr); p = m.predict(Xte)
    cls[n] = dict(cv_mean=cv.mean(), cv_std=cv.std(), accuracy=accuracy_score(yte,p),
        precision=precision_score(yte,p,average="weighted"), recall=recall_score(yte,p,average="weighted"),
        f1=f1_score(yte,p,average="weighted"), macro_f1=f1_score(yte,p,average="macro"))
# tune the strongest ensemble + logistic regression candidates
best_name = max(cls, key=lambda k: cls[k]["cv_mean"])
grids = {"Random Forest": {"m__n_estimators":[100,300],"m__max_depth":[None,8,12],"m__min_samples_leaf":[1,3]},
         "Gradient Boosting": {"m__n_estimators":[100,200],"m__learning_rate":[0.05,0.1],"m__max_depth":[2,3]},
         "Logistic Regression": {"m__C":[0.1,1,10]}, "SVM (RBF)": {"m__C":[0.5,1,5],"m__gamma":["scale",0.05]}}
tuned = {}
for n in ["Random Forest","Gradient Boosting","Logistic Regression"]:
    g = GridSearchCV(models[n], grids[n], cv=skf, scoring="accuracy", n_jobs=-1).fit(Xtr, ytr)
    p = g.predict(Xte)
    tuned[n] = dict(best_params={k.replace("m__",""):v for k,v in g.best_params_.items()}, cv_best=g.best_score_,
        accuracy=accuracy_score(yte,p), precision=precision_score(yte,p,average="weighted"),
        recall=recall_score(yte,p,average="weighted"), f1=f1_score(yte,p,average="weighted"), est=g.best_estimator_)
final_name = max(tuned, key=lambda k: tuned[k]["cv_best"]); final = tuned[final_name]["est"]
pf = final.predict(Xte); proba = final.predict_proba(Xte)
cm = confusion_matrix(yte, pf)
rep = classification_report(yte, pf, target_names=CLASSES, output_dict=True)
Yb = label_binarize(yte, classes=[0,1,2]); roc = {}
for i,c in enumerate(CLASSES):
    fpr,tpr,_ = roc_curve(Yb[:,i], proba[:,i]); roc[c]=(fpr,tpr,auc(fpr,tpr))
# regression
regs = {"Linear Regression": pipe(LinearRegression()),
        "Random Forest Regressor": pipe(RandomForestRegressor(n_estimators=300, random_state=42)),
        "Gradient Boosting Regressor": pipe(GradientBoostingRegressor(random_state=42))}
reg = {}
for n,m in regs.items():
    m.fit(Xtr, yrtr); p = m.predict(Xte)
    reg[n] = dict(mae=mean_absolute_error(yrte,p), rmse=float(np.sqrt(mean_squared_error(yrte,p))), r2=r2_score(yrte,p))
reg_best = min(reg, key=lambda k: reg[k]["rmse"]); rmodel = regs[reg_best]; rp = rmodel.predict(Xte)
# ---- importance
rf = final.named_steps["m"]
imp = getattr(rf, "feature_importances_", None)
if imp is None:
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(final, Xte, yte, n_repeats=10, random_state=42).importances_mean
imp = pd.Series(imp, index=FEATS).sort_values()
# ---- save
joblib.dump(final, "models/classifier.pkl"); joblib.dump(rmodel, "models/regressor.pkl")
json.dump({"features":FEATS,"classes":CLASSES}, open("models/meta.json","w"))
R.update(classification={k:{a:float(b) for a,b in v.items()} for k,v in cls.items()},
  tuned={k:{**{a:(float(b) if not isinstance(b,(dict,Pipeline)) else b) for a,b in v.items() if a!="est"}} for k,v in tuned.items()},
  final_name=final_name, confusion=cm.tolist(), report={k:{a:float(b) for a,b in v.items()} if isinstance(v,dict) else float(v) for k,v in rep.items()},
  roc_auc={c:float(roc[c][2]) for c in CLASSES}, regression={k:{a:float(b) for a,b in v.items()} for k,v in reg.items()},
  reg_best=reg_best, importance=imp.sort_values(ascending=False).round(4).to_dict(), best_untuned=best_name,
  final_acc=float(accuracy_score(yte,pf)))
json.dump(R, open("results.json","w"), indent=1, default=str)
# ---- figures
def save(n): plt.tight_layout(); plt.savefig(f"figures/{n}.png", dpi=170); plt.close()
pal = {"At-Risk":"#d9534f","Average":"#f0ad4e","High":"#5cb85c"}
plt.figure(figsize=(6,4)); o=df.performance.value_counts().reindex(CLASSES)
ax=sns.barplot(x=o.index,y=o.values,palette=[pal[c] for c in o.index],hue=o.index,legend=False)
for i,v in enumerate(o.values): ax.text(i,v+8,str(v),ha="center")
plt.xlabel("Performance category"); plt.ylabel("Number of students"); plt.title("Class distribution of the dataset"); save("fig_class_dist")
df[FEATS+["final_marks"]].hist(bins=25, figsize=(11,7), color="#3b6fb6", edgecolor="white"); plt.suptitle("Feature distributions", y=1.0); save("fig_hist")
plt.figure(figsize=(8,6.3)); sns.heatmap(df[FEATS+["final_marks"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation matrix"); save("fig_corr")
fig,ax=plt.subplots(1,3,figsize=(13,4))
for a,f in zip(ax,["study_hours","attendance","previous_marks"]):
    sns.scatterplot(data=df,x=f,y="final_marks",hue="performance",palette=pal,ax=a,s=18,alpha=.7,hue_order=CLASSES); a.set_title(f"Final marks vs {f}")
save("fig_scatter")
fig,ax=plt.subplots(1,3,figsize=(13,4))
for a,f in zip(ax,["attendance","study_hours","previous_marks"]):
    sns.boxplot(data=df,x="performance",y=f,order=CLASSES,palette=pal,hue="performance",legend=False,ax=a); a.set_title(f"{f} by category")
save("fig_box")
comp = pd.DataFrame(cls).T[["accuracy","precision","recall","f1"]]
comp.plot(kind="bar", figsize=(11,5), colormap="viridis", width=.8); plt.ylim(0.5,1.08); plt.xticks(rotation=25,ha="right")
plt.ylabel("Score"); plt.title("Model comparison on the test set (weighted metrics)"); plt.legend(loc="upper center", ncol=4); save("fig_model_comp")
plt.figure(figsize=(7,4.5)); cvm=pd.Series({k:v["cv_mean"] for k,v in cls.items()}); cvs=pd.Series({k:v["cv_std"] for k,v in cls.items()})
plt.barh(cvm.index,cvm.values,xerr=cvs.values,color="#3b6fb6",capsize=4); plt.xlim(0.5,1.0); plt.xlabel("5-fold CV accuracy (mean ± std)"); plt.title("Cross-validation accuracy"); save("fig_cv")
plt.figure(figsize=(6,5)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=CLASSES,yticklabels=CLASSES,cbar=False,annot_kws={"size":14})
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix – {final_name}"); save("fig_cm")
plt.figure(figsize=(6.5,5))
for c in CLASSES: plt.plot(roc[c][0],roc[c][1],color=pal[c],lw=2,label=f"{c} (AUC = {roc[c][2]:.3f})")
plt.plot([0,1],[0,1],"k--",lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves (one-vs-rest)"); plt.legend(loc="lower right"); save("fig_roc")
plt.figure(figsize=(6.5,4.2)); plt.barh(imp.index,imp.values,color="#3b6fb6"); plt.xlabel("Importance"); plt.title(f"Feature importance – {final_name}"); save("fig_imp")
fig,ax=plt.subplots(1,2,figsize=(11,4.6))
ax[0].scatter(yrte,rp,s=16,alpha=.7,color="#3b6fb6"); lo,hi=yrte.min(),yrte.max(); ax[0].plot([lo,hi],[lo,hi],"r--"); ax[0].set_xlabel("Actual final marks"); ax[0].set_ylabel("Predicted final marks"); ax[0].set_title(f"Actual vs predicted – {reg_best}")
ax[1].hist(yrte-rp,bins=25,color="#5cb85c",edgecolor="white"); ax[1].set_title("Residual distribution"); ax[1].set_xlabel("Residual (actual − predicted)"); save("fig_reg")
plt.figure(figsize=(6.5,4.2)); rr=pd.DataFrame(reg).T
plt.bar(rr.index,rr["rmse"],color="#3b6fb6",label="RMSE"); plt.bar(rr.index,rr["mae"],color="#f0ad4e",label="MAE",width=.5)
plt.xticks(rotation=15); plt.ylabel("Error (marks)"); plt.title("Regression error comparison"); plt.legend(); save("fig_reg_comp")
ts,trs,vs = learning_curve(final, Xtr, ytr, cv=skf, train_sizes=np.linspace(.2,1,6), scoring="accuracy", n_jobs=-1)
plt.figure(figsize=(6.5,4.4)); plt.plot(ts,trs.mean(1),"o-",label="Training score"); plt.plot(ts,vs.mean(1),"o-",label="Validation score")
plt.xlabel("Training examples"); plt.ylabel("Accuracy"); plt.title(f"Learning curve – {final_name}"); plt.legend(); save("fig_learning")
print("final:", final_name, R["final_acc"]); print(json.dumps({k:R[k] for k in ["classification","tuned","regression","roc_auc","reg_best"]},indent=1,default=str)[:4000])
