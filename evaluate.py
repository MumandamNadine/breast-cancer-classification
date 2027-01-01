"""Independent WDBC benchmark inspired by the RapidMiner coursework.
Educational only. This is not a clinical diagnostic tool.
"""
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MODELS = {
    'Decision tree': lambda: DecisionTreeClassifier(random_state=SEED, criterion='entropy', max_depth=5),
    'Random forest': lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    'Gaussian naive Bayes': GaussianNB,
    'Logistic regression': lambda: LogisticRegression(max_iter=2000, random_state=SEED),
    'K-nearest neighbors': lambda: KNeighborsClassifier(n_neighbors=5, weights='distance'),
}
VARIANTS = ('All features', 'Top 10 mutual information', 'SMOTE-like oversampling')


def oversample(X, y, seed=SEED):
    """Educational numeric SMOTE-style interpolation among minority neighbours.
    Called only on training data after scaling. Not an exact RapidMiner SMOTE implementation.
    """
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) != 2 or counts.min() < 2:
        raise ValueError('Two classes with at least two observations each are required')
    minor = labels[np.argmin(counts)]
    points = X[y == minor]
    needed = counts.max() - counts.min()
    if not needed:
        return X.copy(), y.copy()
    nn = NearestNeighbors(n_neighbors=min(6, len(points))).fit(points)
    neighbours = nn.kneighbors(points, return_distance=False)
    rng = np.random.default_rng(seed)
    rows = rng.integers(len(points), size=needed)
    chosen = np.array([rng.choice(neighbours[i][neighbours[i] != i]) for i in rows])
    synth = points[rows] + rng.random((needed, 1)) * (points[chosen] - points[rows])
    return np.vstack([X, synth]), np.concatenate([y, np.full(needed, minor)])


def fit_predict(model_name, variant, Xtr, ytr, Xte):
    scaler = StandardScaler().fit(Xtr)
    train, test = scaler.transform(Xtr), scaler.transform(Xte)
    if variant == VARIANTS[1]:
        select = SelectKBest(partial(mutual_info_classif, random_state=SEED), k=10).fit(train, ytr)
        train, test = select.transform(train), select.transform(test)
    elif variant == VARIANTS[2]:
        train, ytr = oversample(train, ytr)
    model = DummyClassifier(strategy='prior') if model_name == 'Majority baseline' else MODELS[model_name]()
    model.fit(train, ytr)
    return model.predict(test), model.predict_proba(test)[:, list(model.classes_).index(1)]


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
                malignant_recall=recall_score(y,pred), malignant_precision=precision_score(y,pred,zero_division=0),
                specificity=tn/(tn+fp), malignant_f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,prob), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main():
    out = Path(__file__).parent
    dataset = load_breast_cancer()
    X = dataset.data
    y = (dataset.target == 0).astype(int)  # malignant is explicitly positive
    Xdev, Xtest, ydev, ytest = train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
    folds = list(StratifiedKFold(n_splits=10,shuffle=True,random_state=SEED).split(Xdev,ydev))
    configs = [('Majority baseline',VARIANTS[0])] + [(m,v) for m in MODELS for v in VARIANTS]
    rows = []
    for name,variant in configs:
        scores=[]
        for tr,va in folds:
            pred, prob = fit_predict(name,variant,Xdev[tr],ydev[tr],Xdev[va])
            scores.append(metrics(ydev[va],pred,prob))
        s=pd.DataFrame(scores)
        row={'model':name,'variant':variant}
        for col in ['accuracy','balanced_accuracy','malignant_recall','malignant_precision','specificity','malignant_f1','roc_auc']:
            row[col+'_mean']=s[col].mean(); row[col+'_sd']=s[col].std()
        for col in ('tn','fp','fn','tp'): row[col]=int(s[col].sum())
        rows.append(row)
    cv=pd.DataFrame(rows).sort_values(['roc_auc_mean','malignant_recall_mean'],ascending=False).reset_index(drop=True)
    cv.to_csv(out/'cv_metrics.csv',index=False,float_format='%.6f')
    top=cv.iloc[0]; pred,prob=fit_predict(top.model,top.variant,Xdev,ydev,Xtest)
    held={'model':top.model,'variant':top.variant,**metrics(ytest,pred,prob)}
    pd.DataFrame([held]).to_csv(out/'holdout_metrics.csv',index=False,float_format='%.6f')
    print('Dataset',X.shape,'malignant',int(y.sum()),'benign',int((y==0).sum()))
    print('Development',len(ydev),'holdout',len(ytest),'holdout malignant',int(ytest.sum()))
    print(cv[['model','variant','roc_auc_mean','accuracy_mean','malignant_recall_mean','fn']].to_string(index=False))
    print('HOLDOUT',held)
    plot=cv[cv.model!='Majority baseline'].copy(); plot['label']=plot.model+' | '+plot.variant
    fig,ax=plt.subplots(figsize=(11,8)); yp=np.arange(len(plot)); ax.barh(yp-.17,plot.roc_auc_mean,.32,label='ROC AUC',color='#32648b'); ax.barh(yp+.17,plot.malignant_recall_mean,.32,label='Malignant recall',color='#d78b50'); ax.set_yticks(yp,plot.label,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,1.04);ax.set_xlabel('Mean across 10 development folds');ax.set_title('Development CV: discrimination and malignant recall');ax.legend(loc='lower right');fig.tight_layout();fig.savefig(out/'cv_comparison.png',dpi=150);plt.close(fig)
    cm=confusion_matrix(ytest,pred,labels=[0,1]); fig,ax=plt.subplots(figsize=(5.4,4.7));ax.imshow(cm,cmap='Blues'); ax.set_xticks([0,1],['Benign','Malignant']);ax.set_yticks([0,1],['Benign','Malignant']);ax.set_xlabel('Predicted class');ax.set_ylabel('True class');ax.set_title('Selected model | held-out test');
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=20)
    fig.tight_layout();fig.savefig(out/'holdout_confusion_matrix.png',dpi=150);plt.close(fig)

if __name__=='__main__': main()
