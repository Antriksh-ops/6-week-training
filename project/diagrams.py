import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
def canvas(w,h):
    f,a=plt.subplots(figsize=(w,h)); a.set_xlim(0,w*10); a.set_ylim(0,h*10); a.axis("off"); return f,a
def box(a,x,y,w,h,t,c="#dbe8f7",ec="#2f5d9b",fs=10,bold=False):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=2",fc=c,ec=ec,lw=1.5))
    a.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",wrap=True)
def arr(a,x1,y1,x2,y2,t=None):
    a.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,lw=1.6,color="#333"))
    if t: a.text((x1+x2)/2,(y1+y2)/2+1.6,t,ha="center",fontsize=8.5)
def save(f,n): f.savefig(f"figures/{n}.png",dpi=170,bbox_inches="tight"); plt.close(f)
# 1 architecture
f,a=canvas(11,5.2)
cols=["#e8f0fb","#fdf1dc","#e6f5e6","#f8e3e3"]
box(a,2,38,22,10,"Data Source\n(synthetic / consent-based\nCSV dataset)",cols[0]); box(a,30,38,22,10,"Data Preprocessing\nCleaning · Scaling\nTrain/Test split",cols[1])
box(a,58,38,22,10,"Model Training\n7 classifiers\n3 regressors",cols[2]); box(a,86,38,22,10,"Evaluation\nAccuracy · F1 · ROC\nMAE · RMSE · R²",cols[3])
for x in (24,52,80): arr(a,x+0.6,43,x+5.4,43)
box(a,58,10,22,10,"Saved Best Model\n(joblib .pkl)",cols[2]); arr(a,69,38,69,20.8); arr(a,91,38,80.8,17)
box(a,30,10,22,10,"Prediction Module\npredict.py",cols[1]); arr(a,57.4,15,52.6,15)
box(a,2,10,22,10,"User Interface\n(Streamlit web app)",cols[0]); arr(a,29.4,15,24.6,15); 
a.text(55,54,"System Architecture – Student Performance Prediction",ha="center",fontsize=13,fontweight="bold"); save(f,"fig_architecture")
# 2 flowchart
f,a=canvas(6,8.8)
steps=[("Start","#d9ead3"),("Collect / generate dataset","#dbe8f7"),("Clean data & check missing values","#dbe8f7"),("Exploratory data analysis","#dbe8f7"),
("Split into training (80%) and test (20%) sets","#fdf1dc"),("Scale features (StandardScaler)","#fdf1dc"),("Train models + 5-fold cross-validation","#e6f5e6"),
("Evaluate on held-out test set","#f8e3e3"),("Select best model & save (.pkl)","#e6f5e6"),("User enters student values in UI","#dbe8f7"),("Display predicted category & marks","#dbe8f7"),("End","#f4cccc")]
H=88/len(steps)
for i,(t,c) in enumerate(steps):
    y=88-(i+1)*H+1; box(a,12,y,36,H-4.2,t,c,fs=9.5)
    if i<len(steps)-1: arr(a,30,y-0.2,30,y-H+(H-4.2)+0.4-4.0+3.6)
a.set_xlim(0,60); save(f,"fig_flowchart")
# 3 ML pipeline
f,a=canvas(11,2.6)
labs=["Raw data","Pre-\nprocessing","Feature\nscaling","Model\ntraining","Hyper-param\ntuning","Evaluation","Deployment"]
for i,l in enumerate(labs):
    box(a,2+i*15.2,8,12,10,l,["#dbe8f7","#fdf1dc","#fdf1dc","#e6f5e6","#e6f5e6","#f8e3e3","#e1d5f0"][i],fs=9)
    if i<6: arr(a,14.4+i*15.2,13,17.2+i*15.2,13)
save(f,"fig_pipeline")
# 4 data flow diagram
f,a=canvas(10,4.8)
a.add_patch(Rectangle((3,20),16,10,fc="#e8f0fb",ec="#2f5d9b",lw=1.5)); a.text(11,25,"User /\nTeacher",ha="center",va="center")
for (x,y,t) in [(40,34,"1.0\nValidate\ninput"),(62,34,"2.0\nScale\nfeatures"),(84,34,"3.0\nPredict\nusing model")]:
    a.add_patch(Circle((x,y),8.5,fc="#fdf1dc",ec="#c77c02",lw=1.5)); a.text(x,y,t,ha="center",va="center",fontsize=9)
a.add_patch(Rectangle((55,6),30,8,fc="#e6f5e6",ec="#2d7a2d",lw=1.5)); a.text(70,10,"D1: Saved model (.pkl)",ha="center",va="center")
arr(a,19.4,27.5,31.6,33,"student values"); arr(a,48.6,34,53.4,34); arr(a,70.6,34,75.4,34); arr(a,72,14.4,80,26,"load"); arr(a,78,26.5,19.4,22.5); a.text(48,25.6,"result: category + marks",ha="center",fontsize=8.5)
a.text(50,49,"Data Flow Diagram (Level 1)",ha="center",fontsize=12,fontweight="bold"); a.set_ylim(0,52); save(f,"fig_dfd")
# 5 UI wireframe
f,a=canvas(9,6)
a.add_patch(Rectangle((2,2),86,56,fc="white",ec="#444",lw=2)); a.add_patch(Rectangle((2,52),86,6,fc="#2f5d9b"))
a.text(45,55,"Student Performance Predictor",color="white",ha="center",va="center",fontsize=12,fontweight="bold")
a.add_patch(Rectangle((5,6),30,43,fc="#f1f4f9",ec="#aab")); a.text(20,46,"Inputs (sidebar)",ha="center",fontweight="bold",fontsize=10)
for i,l in enumerate(["Attendance (%)","Study hours / day","Previous marks","Assignment score","Sleep hours","Participation (1-10)","Parental support"]):
    y=41-i*4.4; a.text(7,y,l,fontsize=8.5); a.add_patch(Rectangle((7,y-2.6),26,1.2,fc="#ccd",ec="none")); a.add_patch(Circle((7+26*(0.35+0.08*i),y-2),0.9,fc="#2f5d9b"))
a.add_patch(Rectangle((10,7.5),20,3,fc="#5cb85c",ec="none")); a.text(20,9,"Predict",ha="center",va="center",color="white",fontweight="bold")
a.add_patch(Rectangle((39,34),46,14,fc="#e6f5e6",ec="#2d7a2d")); a.text(62,43,"Predicted category: AVERAGE",ha="center",fontsize=11,fontweight="bold"); a.text(62,38,"Estimated final marks: 61.4 / 100",ha="center",fontsize=10)
a.add_patch(Rectangle((39,15),46,16,fc="#f9f9f9",ec="#aab")); a.text(62,28,"Class probabilities",ha="center",fontsize=9,fontweight="bold")
for i,(l,v,c) in enumerate([("At-Risk",.02,"#d9534f"),("Average",.93,"#f0ad4e"),("High",.05,"#5cb85c")]):
    y=24-i*3.6; a.text(42,y,l,fontsize=8,va="center"); a.add_patch(Rectangle((52,y-1),30*v,2,fc=c))
a.add_patch(Rectangle((39,6),46,6,fc="#fff7e0",ec="#c77c02")); a.text(62,9,"Note: predictions are estimates, not grades",ha="center",fontsize=8.5)
a.set_xlim(0,90); a.set_ylim(0,60); save(f,"fig_ui")
# 6 use case
f,a=canvas(9,4.8)
a.add_patch(Rectangle((30,3),40,40,fc="#f6f8fb",ec="#2f5d9b",lw=1.5)); a.text(50,40,"Student Performance Prediction System",ha="center",fontweight="bold",fontsize=10)
for i,t in enumerate(["Enter student data","View predicted category","View estimated marks","Review class probabilities","Retrain model (admin)"]):
    y=34-i*7; a.add_patch(matplotlib.patches.Ellipse((50,y),32,5.2,fc="#fdf1dc",ec="#c77c02")); a.text(50,y,t,ha="center",va="center",fontsize=9)
a.text(10,22,"☺",fontsize=30,ha="center"); a.text(10,15,"Teacher /\nStudent",ha="center",fontsize=9); a.text(90,22,"☺",fontsize=30,ha="center"); a.text(90,15,"Administrator",ha="center",fontsize=9)
for i in range(4): a.plot([15,34],[22,34-i*7],color="#555",lw=1)
a.plot([85,66],[22,6],color="#555",lw=1); a.set_xlim(0,100); a.set_ylim(0,46); save(f,"fig_usecase")
# 7 train/test split
f,a=canvas(8,1.6)
a.add_patch(Rectangle((5,6),60,6,fc="#5b8bd0")); a.add_patch(Rectangle((65,6),15,6,fc="#f0ad4e"))
a.text(35,9,"Training set – 960 students (80%)",ha="center",va="center",color="white",fontweight="bold",fontsize=9.5); a.text(72.5,9,"Test – 240 (20%)",ha="center",va="center",fontsize=9,fontweight="bold")
a.set_xlim(0,85); a.set_ylim(0,16); save(f,"fig_split")
# 8 sigmoid / logistic concept
f=plt.figure(figsize=(6.4,3.8)); x=np.linspace(-8,8,200); plt.plot(x,1/(1+np.exp(-x)),lw=2.5,color="#2f5d9b"); plt.axhline(.5,ls="--",color="gray"); plt.axvline(0,ls="--",color="gray")
plt.xlabel("z = w·x + b"); plt.ylabel("Probability"); plt.title("Sigmoid (logistic) function"); plt.grid(alpha=.3); save(f,"fig_sigmoid")
# 9 random forest concept
f,a=canvas(9,3.6)
for i in range(3):
    x=8+i*28; box(a,x,26,16,6,f"Tree {i+1}",fs=9); box(a,x-4,12,10,5,"split",fs=8); box(a,x+10,12,10,5,"split",fs=8)
    arr(a,x+8,26,x+1,17.6); arr(a,x+8,26,x+15,17.6)
box(a,24,0.5,40,6,"Majority vote → predicted class",c="#e6f5e6",ec="#2d7a2d",fs=9.5)
for i in range(3): arr(a,16+i*28,11.6,44,7.4)
a.set_xlim(0,90); a.set_ylim(0,36); save(f,"fig_rf")
# 10 SDG mapping
f,a=canvas(8,2.4)
for i,(t,c) in enumerate([("SDG 4\nQuality Education","#c5192d"),("SDG 8\nDecent Work &\nEconomic Growth","#a21942"),("SDG 9\nIndustry, Innovation\n& Infrastructure","#fd6925")]):
    a.add_patch(Rectangle((3+i*26,3),24,17,fc=c)); a.text(15+i*26,11.5,t,ha="center",va="center",color="white",fontweight="bold",fontsize=9)
a.set_xlim(0,82); a.set_ylim(0,23); save(f,"fig_sdg")
print("ok")
