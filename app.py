import streamlit as st

import pandas as pd

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

df = pd.DataFrame({

    "Experience": [1, 2, 3, 4, 5, 6, 7, 8],

    "Education": ["12th", "Graduate", "Graduate", "Graduate", "Postgraduate", "Postgraduate", "Postgraduate", "Postgraduate"],

    "Role": ["Intern", "Junior", "Junior", "Mid", "Mid", "Senior", "Senior", "Lead"],

    "Salary": [18000, 25000, 28000, 35000, 42000, 52000, 60000, 72000]

})

X = df[["Experience", "Education", "Role"]]

y = df["Salary"]

preprocess = ColumnTransformer(

    transformers=[

        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Education", "Role"])

    ],

    remainder="passthrough"

)

pipe = Pipeline(steps=[

    ("preprocess", preprocess),

    ("model", LinearRegression())

])

pipe.fit(X, y)

st.title("ML Pipeline Demo")

experience = st.number_input("Experience", min_value=0)

education = st.selectbox("Education", ["12th", "Graduate", "Postgraduate"])

role = st.selectbox("Role", ["Intern", "Junior", "Mid", "Senior", "Lead"])

input_df = pd.DataFrame([{

    "Experience": experience,

    "Education": education,

    "Role": role

}])

if st.button("Predict"):

    prediction = pipe.predict(input_df)[0]

    st.success(f"Predicted Salary: ₹{int(prediction)}")
