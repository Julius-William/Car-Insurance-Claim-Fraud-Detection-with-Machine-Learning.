import streamlit as st
import pandas as pd
import pickle
import json
import numpy as np
import joblib


# Load Model
loaded_model = joblib.load('deployment/Milestone2_JuliusWilliam/model/best_model.joblib')


def run():
# Membuat form 
    with st.form('Data Ajuan'):
        months_as_customer = st.number_input('Months as Customer (bulan):', value=67)
        age = st.number_input('Masukkan usia pemain:', min_value=0, max_value=100, value=67)
        policy_deductable = st.selectbox("Policy Deductible", options=[500, 1000, 2000])
        umbrella_limit = st.number_input('Berapa Umbrella Limit:', min_value=0, max_value=100000000, value=67)
        capital_gains = st.number_input('Capital Gain:', min_value=0, value=0)
        number_of_vehicles_involved = st.selectbox('Number of Vehicles Involved', options=(1, 2, 3, 4))
        bodily_injuries = st.selectbox('Bodily Injured', options=(0, 1, 2))
        witnesses = st.selectbox('Number of Witnesses', options=(0, 1, 2, 3))
        total_claim_amount = st.number_input('Total Claim Amount', min_value=0, value=20)
        incident_severity = st.selectbox('Incident Severity', options=('Trivial Damage', 'Minor Damage', 'Major Damage', 'Total Loss'))
        incident_type = st.selectbox('Incident Type', options=('Parked Car', 'Vehicle Theft', 'Single Vehicle Collision', 'Multi-vehicle Collision'))
        collision_type = st.selectbox('Collision Type', options=('None', 'Front Collision', 'Rear Collision', 'Side Collision'))
        authorities_contacted = st.selectbox('Authorities Contacted', options=('Police', 'Ambulance', 'Fire', 'Other'))
        predict = st.form_submit_button('Predict')

        data_inf = {
            'months_as_customer': months_as_customer,
            'age': age,
            'policy_deductable': policy_deductable,
            'umbrella_limit': umbrella_limit,
            'capital-gains': capital_gains, 
            'number_of_vehicles_involved': number_of_vehicles_involved,
            'bodily_injuries': bodily_injuries,
            'witnesses': witnesses,
            'total_claim_amount': total_claim_amount,
            'incident_severity': incident_severity,
            'incident_type': incident_type,
            'collision_type': collision_type,
            'authorities_contacted': authorities_contacted
        }

    if predict:
        data_inf = pd.DataFrame([data_inf])
        st.dataframe(data_inf)

        predicted = loaded_model.predict(data_inf)
        if predicted == 0:
            st.write(f'Ajuan Klaim Fraud') 
        else:
            predicted== 'Fraud'  
            st.write(f'Ajuan Klaim Bukan Fraud')  # Tambah [0] biar ambil nilai pertama

if __name__=='__main__':
   run()