import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SequentialFeatureSelector
from lime.lime_tabular import LimeTabularExplainer
import shap

def balance_dataset(df, label_col='Label', n_samples=28):
    df_class0 = df[df[label_col] == 0].sample(n=n_samples, random_state=42)
    df_class1 = df[df[label_col] == 1].sample(n=n_samples, random_state=42)

    df_balanced = pd.concat([df_class0, df_class1])

    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_balanced

#A1
def correlation(df):
    return df.corr(numeric_only=True)

def plot_heatmap(corr):
    plt.figure()
    sns.heatmap(corr,annot=True,cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.show()

#A2 and A3 
def apply_pca(X_train,X_test,variance=0.99):
    pca=PCA(n_components=variance)
    X_train_pca=pca.fit_transform(X_train)
    X_test_pca=pca.transform(X_test)
    return X_train_pca,X_test_pca,pca

def train_test_model(X_train,X_test,y_train,y_test):
    model=RandomForestClassifier(class_weight="balanced", random_state=42)
    model.fit(X_train,y_train)
    y_pred=model.predict(X_test)
    acc=accuracy_score(y_test,y_pred)
    report=classification_report(y_test,y_pred,zero_division=0)
    return acc,report,model

#A4
def apply_sfs(X_train,y_train,n_features):
    model=RandomForestClassifier(class_weight="balanced", random_state=42)
    sfs=SequentialFeatureSelector(model,n_features_to_select=n_features,direction="forward",scoring="accuracy")
    sfs.fit(X_train,y_train)
    return sfs

#A5
def apply_lime(X_train,X_test,model,feature_names):
    explainer=LimeTabularExplainer(X_train,feature_names=feature_names,class_names=['HC','PD'],mode='classification')
    exp=explainer.explain_instance(X_test[0],model.predict_proba)
    return exp

def apply_shap(model,X_test):
    explainer=shap.TreeExplainer(model)
    shap_values=explainer.shap_values(X_test)
    return shap_values,explainer

if __name__ == "__main__":
    df=pd.read_csv("final_features_dataset_rest1.csv")
    df=balance_dataset(df,label_col='Label',n_samples=28)
    X=df.drop(columns=['Label'])
    y=df['Label']
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    corr=correlation(df)
    plot_heatmap(corr)
    
    #A2
    print("without pca")
    acc_without_pca,report_without_pca,_=train_test_model(X_train,X_test,y_train,y_test)
    print(f"Accuracy without pca:{acc_without_pca}")
    print(report_without_pca)
     
    print("with pca of var 99")
    X_train_pca,X_test_pca,pca=apply_pca(X_train,X_test)
    acc_with_pca,report_with_pca,_=train_test_model(X_train_pca,X_test_pca,y_train,y_test)
    print(f"Accuracy with pca:{acc_with_pca}")
    print(report_with_pca)
    
    #A3
    print("with pca of var 95")
    X_train_pca,X_test_pca,pca=apply_pca(X_train,X_test,0.95)
    acc_with_pca1,report_with_pca1,_=train_test_model(X_train_pca,X_test_pca,y_train,y_test)
    print(f"Accuracy with pca:{acc_with_pca1}")
    print(report_with_pca1)
    
    #A4
    n_features=5
    sfs=apply_sfs(X_train,y_train,n_features)
    X_train_sfs=sfs.transform(X_train)
    X_test_sfs=sfs.transform(X_test)
    acc_sfs,report_sfs,_=train_test_model(X_train_sfs,X_test_sfs,y_train,y_test)
    print(f"Accuracy of sfs:{acc_sfs}")
    print(report_sfs)
    
    acc,report,model=train_test_model(X_train,X_test,y_train,y_test)
    
    #A5
    exp=apply_lime(X_train,X_test,model,X.columns.tolist())
    print(exp.as_list())
    shap_values,explainer=apply_shap(model,X_test)
    shap.summary_plot(shap_values,X_test,feature_names=X.columns)