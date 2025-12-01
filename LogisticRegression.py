from sklearn.datasets import fetch_california_housing
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris

# Adatok betöltése
data = fetch_california_housing()

#IRIS példa adatok betöltése
iris = load_iris()

# Adatok előkészítése
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

X1 = iris.data
y1 = iris.target

# Kiszűrjük az outliereket IQR módszerrel
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
X = X[~((X < (Q1 - 1.5 * IQR)) |(X > (Q3 + 1.5 * IQR))).any(axis=1)]
y = y[X.index]

# Adatok felosztása tanító és tesztelő halmazra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.3, random_state=42)

# Lineáris regresszió modell létrehozása és kiértékelése
linear_model = LinearRegression().fit(X_train, y_train)

# Logisztikus regresszió modell létrehozása és kiértékelése (példaként)
pipe = Pipeline([('scaler', StandardScaler()), 
                 ('logistic', LogisticRegression(max_iter=1000))])
pipe.fit(X1_train, y1_train)

# Előrejelzések készítése és MAE számítása
y_pred_linear = linear_model.predict(X_test)
MAE = mean_absolute_error(y_test, y_pred_linear)

# Logisztikus regresszió előrejelzés és MAE számítása
y1_pred_logistic = pipe.predict(X1_test)
MAE_logistic = mean_absolute_error(y1_test, y1_pred_logistic)
accuracy = accuracy_score(y1_test, y1_pred_logistic)
conf_matrix = confusion_matrix(y1_test, y1_pred_logistic)
report = classification_report(y1_test, y1_pred_logistic)

# Eredmények kiíratása és ábrázolása
print(f"MAE: {MAE}, Predikció: {y_pred_linear}")
print(f"Logisztikus Regresszió MAE: {MAE_logistic}, /n Predikció: {y1_pred_logistic} /n Accuracy: {accuracy} /n ")
print(f"Report: \n{report}")

# Valódi vs Predikált értékek ábrázolása
plt.figure(figsize=(15, 10))

# ---- LINEÁRIS ----
plt.subplot(2, 1, 1)
plt.scatter(y_test, y_pred_linear, alpha=0.5, color='green')
# Referenciavonal (tökéletes egyezés)
min_val = min(y_test.min(), y_pred_linear.min())
max_val = max(y_test.max(), y_pred_linear.max())
plt.plot([min_val, max_val], [min_val, max_val])   # y=x vonal
plt.title('Valódi vs Predikált értékek - Lineáris Regresszió')
plt.xlabel('Valódi értékek')
plt.ylabel('Predikált értékek')

# ---- LOGISZTIKUS ----
plt.subplot(2, 1, 2)
plt.scatter(y1_test, y1_pred_logistic, alpha=0.5, color='orange')
# Referenciavonal
min_val2 = min(y_test.min(), y1_pred_logistic.min())
max_val2 = max(y_test.max(), y1_pred_logistic.max())
plt.plot([min_val2, max_val2], [min_val2, max_val2])
plt.title('Valódi vs Predikált értékek - Logisztikus Regresszió')
plt.xlabel('Valódi értékek')
plt.ylabel('Predikált értékek')

plt.show()