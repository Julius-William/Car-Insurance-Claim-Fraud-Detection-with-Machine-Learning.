# Car Incurance Claim Fraud Detection with Machine Learning

## Repository Outline
`Bagian ini menjelaskan secara singkat konten/isi dari file yang dipush ke repository`

Contoh:
```
1. README.md - Penjelasan gambaran umum project
2. P1M2_julius_william.ipynb - Notebook ini berisicode python untuk data modeling. Mulai dari data loading, cleaning, feature engineering, model definition, training dan evaluation.
3. P1M2_julius_william_inf.ipynb - Notebook ini berisini hasil inferencing model terbaik dari notebook P1M2_julius_william.ipynb.
4. P1M2_julius_william_conceptual.txt - File txt ini berisi jawaban esai mengenai bagging, random forest, boosting dan cross validation.
5. best_model.joblib - adalah model terbaik yang ditemukan di P1M2_julius_william.ipynb.
6. eda.py - ini berisi script untuk jalanin deployment eda
7. predict.py - ini berisi script untuk jalanin deployment prediction
8. streamlit_app.py - ini berisi script untuk jalanin deployment gabungan eda dan prediction
```

## Problem Background
`Indonesia adalah salah satu negara dengan jumlah kendaraan (mobil dan motor) terbanyak di dunia, sehingga kecelakaan saat berkemudi sangat memungkinan. Oleh karena itu, perusahaan asuransi kendaraan menawarkan proteksi terhadap kendaraan pribadi. Tetapi, jika terjadi banyak klaim besar perusahaan akan mengalami kerugian yang besar, namun peluang kecelakaan sudah difaktorkan oleh perusahaan asruansi sehingga mereka dapat mengantisipasi ada berapa kecelakaan setiap periodenya. Tapi, jika ada yang memalsukan klaim asuransi ini akan merugikan perusahaan secara signifikan. Jadi tujuan utama adalah untuk membuat sebuah model yang dapat memprediksi/ klasifikasi apakah ajuan klaim tersebut fraud atau tidak fraud. Akan diutamakan untuk membuat model dengan nilai recall yang tinggi karena jika model mengidentifikasi bahwa itu bukan fraud tapi aslinya fraud ini akan merugikan bagi perusahaan.`

## Project Output
`Output projek ini adalah deployment eda dan prediction model.`

## Data
`Data yang digunakan adalah data asuransi mobil yang diambil dari kaggle, kususnya data fraud asuransi mobil.`

## Method
`Pada tugas ini digunakan beberapa methode seperti KNN, SVM, Decision Tree, Random Forest, dan XGBoost. Selain algoritma modeling digunakan beberapa teknik seperti Z score dan Turkey's Rule untukk handling outlier.`

## Stacks

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os, joblib

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder, OrdinalEncoder
from feature_engine.outliers import Winsorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
'''

## Reference
`https://www.kaggle.com/datasets/arpan129/insurance-fraud-detection?resource=download`

---
