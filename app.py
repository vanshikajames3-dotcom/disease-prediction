import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)

st.title("Breast cancer classifier")
st.caption("A student learning project, not a diagnostic tool.")

n = st.slider("Pick a test patient", 1, len(X_test), 1)
patient = X_test.iloc[[n - 1]]
pred = model.predict(patient)[0]
prob = model.predict_proba(patient)[0]
names = ["Malignant", "Benign"]

st.subheader(f"Prediction: {names[pred]}")
st.write(f"Probability of malignant: {prob[0]:.1%}")
st.write(f"Actual diagnosis: {names[y_test.iloc[n - 1]]}")
st.dataframe(patient.T)
