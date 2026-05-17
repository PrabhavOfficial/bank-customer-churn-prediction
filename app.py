import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# =========================
# LOAD MODEL
# =========================

model = joblib.load('models/churn_model.pkl')
columns = joblib.load('models/model_columns.pkl')

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title='Bank Customer Churn Prediction',
    layout='wide'
)

st.title('Predictive Modeling & Risk Scoring for Bank Customer Churn')

st.markdown('### Customer Churn Risk Calculator')

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header('Customer Information')

credit_score = st.sidebar.slider('Credit Score', 300, 900, 650)
age = st.sidebar.slider('Age', 18, 100, 35)
tenure = st.sidebar.slider('Tenure', 0, 10, 5)
balance = st.sidebar.number_input('Balance', 0.0, 300000.0, 50000.0)
num_products = st.sidebar.slider('Number of Products', 1, 4, 2)
has_card = st.sidebar.selectbox('Has Credit Card', [0,1])
is_active = st.sidebar.selectbox('Is Active Member', [0,1])
salary = st.sidebar.number_input('Estimated Salary', 0.0, 300000.0, 100000.0)

geography = st.sidebar.selectbox(
    'Geography',
    ['France', 'Germany', 'Spain']
)

gender = st.sidebar.selectbox(
    'Gender',
    ['Male', 'Female']
)

# =========================
# FEATURE ENGINEERING
# =========================

balance_salary_ratio = balance / (salary + 1)
product_usage = num_products * is_active
age_tenure = age * tenure

# =========================
# INPUT DATAFRAME
# =========================

input_data = {
    'CreditScore': credit_score,
    'Age': age,
    'Tenure': tenure,
    'Balance': balance,
    'NumOfProducts': num_products,
    'HasCrCard': has_card,
    'IsActiveMember': is_active,
    'EstimatedSalary': salary,
    'BalanceSalaryRatio': balance_salary_ratio,
    'ProductUsage': product_usage,
    'AgeTenure': age_tenure,
    'Geography_Germany': 0,
    'Geography_Spain': 0,
    'Gender_Male': 0
}

# Geography Encoding

if geography == 'Germany':
    input_data['Geography_Germany'] = 1

elif geography == 'Spain':
    input_data['Geography_Spain'] = 1

# Gender Encoding

if gender == 'Male':
    input_data['Gender_Male'] = 1

input_df = pd.DataFrame([input_data])

# Match training columns

input_df = input_df.reindex(columns=columns, fill_value=0)

# =========================
# PREDICTION
# =========================

if st.button('Predict Churn Risk'):

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader('Prediction Result')

    st.metric(
        'Churn Probability',
        f'{probability:.2%}'
    )

    if probability >= 0.70:
        risk = 'High Risk'
        st.error(f'Customer is {risk}')

    elif probability >= 0.40:
        risk = 'Medium Risk'
        st.warning(f'Customer is {risk}')

    else:
        risk = 'Low Risk'
        st.success(f'Customer is {risk}')

    # Probability Chart

    chart_df = pd.DataFrame({
        'Category': ['Retention Probability', 'Churn Probability'],
        'Value': [1 - probability, probability]
    })

    fig = px.pie(
        chart_df,
        names='Category',
        values='Value',
        title='Customer Risk Distribution'
    )

    st.plotly_chart(fig)

    # Recommendations

    st.subheader('Business Recommendations')

    if probability >= 0.70:
        st.write('- Immediate retention campaign')
        st.write('- Personalized offers')
        st.write('- Relationship manager intervention')

    elif probability >= 0.40:
        st.write('- Engagement campaign')
        st.write('- Product recommendations')

    else:
        st.write('- Maintain customer loyalty')
        st.write('- Offer premium services')