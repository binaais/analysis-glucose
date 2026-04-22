import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import( classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay)

dataseti=pd.read_csv("prove.csv")
targetKolona="avg_glucose_level"
X=dataseti.drop(targetKolona,axis=1)
y=dataseti[targetKolona]
Xtr, Xtestim, ytr, ytestim= train_test_split(X, y , test_size=0.2, random_state=42) #testimi edhe trajnimi ne 20 me 80
#random forest ose pylli random

rf=RandomForestClassifier(n_estimators=100,random_state=42,class_weight='balanced')
rf.fit(Xtr,ytr)
yparashikuarf=rf.predict(Xtestim)
print("Random Forest (Pylli random)")
print(classification_report(ytestim,yparashikuarf))
print("saktesia:", accuracy_score(ytestim,yparashikuarf)) 


# decision tree ose pema e vendimeve
tree=DecisionTreeClassifier(random_state=42,class_weight='balanced')
tree.fit(Xtr,ytr)
yparashikuar=tree.predict(Xtestim)
print("Decision Tree ")
print(classification_report(ytestim,yparashikuar))
print("Saktesia:", accuracy_score(ytestim,yparashikuar))
#matrica e konfuzionit
cmtree=confusion_matrix(ytestim,yparashikuar)
shfaqT=ConfusionMatrixDisplay(confusion_matrix=cmtree)
shfaqT.plot()
plt.title("Matrica e konfuzionit")
plt.show()


