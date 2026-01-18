import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run():
    st.title('Car Insurance Fraud Data Exploration')
    
    st.image('.\deployment\Milestone2_JuliusWilliam\Gambar\Insurance-Fraud.png', caption='Source: www.wakeel.com')

    st.markdown('Car insurance fraud adalah salah satu masalah terbesar yang dihadapi perusahaan asuransi mobil. Ketika terjadi sebuah klaim tapi klaim tersebut adalah fraud, hal ini sangat merugikan bagi perusahaan asuransi mobil. Oleh kerena itu, akan dibuat sebuah model yang dapat mendeteksi apakah ajuan kalim fraud atau tidak dengan menggunakan mechine learning. Sebelum itu, akan dilakukan Exploratory Data Analysis (EDA) terhadap data yang didapatkan dari [kaggle](https://www.kaggle.com/datasets/arpan129/insurance-fraud-detection?resource=download).')

    st.header('Dataset')

    df=pd.read_csv('data.csv')
    
    st.dataframe(df)
    st.markdown('Dataset ini memiliki 38 kolom dan 1000 baris, karena data memiliki banyak kolom akan dilakukan EDA untuk lebih mengenal karakteristik dari data.')

    st.header('Explortory Data Analysis')
    st.subheader('Barchart Jumlah Terhadap Data Fraud')

    kolom = st.selectbox(
        "Pilih kolom yang akan divisualisasikan.",
        options=['witnesses','insured_education_level','incident_hour_of_the_day','collision_type']
    )

    edu_counts = df[kolom][(df['fraud_reported']=='Y')].value_counts().sort_values(ascending=False)

    fig=plt.figure(figsize=(7,4))
    plt.bar(edu_counts.index, edu_counts.values, color='skyblue', edgecolor='black')
    plt.title(f'Jumlah Ajuan Fraud per {kolom}')
    plt.xlabel(f'{kolom}')
    plt.ylabel('Jumlah Ajuan')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()
    st.pyplot(fig)

    if kolom=='witnesses':
        st.markdown('Dapat dilihat bahwa jumlah witnesses tidak terlalu jauh berbeda untuk total ajuan fraud.')
    elif kolom=='insured_education_level':
        st.markdown('Dapat dilihat bahwa orang dengan gelar JD(Juris Doctor) melakukakn paling bannyak ajuan klaim. Tapi dapat dilihat tidak jauh berbeda dengan yang lain. Dan pola yang sama dapat dilihat juga pada data kusus fraud. Ini mengindikasikakn tidak mempengaruhi fraud, tapi akan di telusurii lebih dalam di feature selection. ')
    elif kolom=='incident_hour_of_the_day':
        st.markdown('Dari grafik diatas dapat dilihat 5 jam paling sering terjadinya kecelakaan yang fraud letak pada jam 16, 10, 14, dan 23, dan 18. Tapi feature ini akan di telusuri lebih dalama saat feature selection.')
    elif kolom=='collision_type':
        st.markdown('Dapat dilihat paling banyak kecelakaan yang terjadi tapi fraud adalah tabrakan belakang. Salah satu kemunngkinan hal ini terjadi adalah diluar negri sering terjadi hal namanya "break check". Break check adalah ketika mobil didepan tiba-tiba rem mendadak sehingga ditabrak dari belakang. Mungkin ini menjadi salah satu alasan mengapa tabrakan paling banyak adalah rear collision.')

    st.subheader('Proporsi Male dan Female')

    # Hitung jumlah masing-masing kategori
    gender_counts = df['insured_sex'].value_counts()

    # Buat pie chart
    fig=plt.figure(figsize=(5,5))
    plt.pie(gender_counts, labels=gender_counts.index, autopct='%.1f%%', startangle=90, colors=['#66b3ff','#ff9999'])
    plt.title('Proporsi Jenis Kelamin')
    plt.show()
    st.pyplot(fig)

    # Hitung jumlah masing-masing kategori
    gender_counts = df['insured_sex'][(df['fraud_reported']=='Y')].value_counts()

    # Buat pie chart
    fig=plt.figure(figsize=(5,5))
    plt.pie(gender_counts, labels=gender_counts.index, autopct='%.1f%%', startangle=90, colors=['#66b3ff','#ff9999'])
    plt.title('Proporsi Jenis Kelamin (Fraud Only)')
    plt.show()
    st.pyplot(fig)

    st.markdown('Dari hasil diatas dapat dilihat untuk data keseluruhan dan  data fraud, proporsi female dan male cukup imbang, ini dapat indikasikan bahwa tidak ada pengaruh terhadap fraud atau tidak.')


    st.subheader('Rata-rata nilai terhadap Fraud/ Bukan')

    kolom = st.selectbox(
        "Pilih kolom yang akan divisualisasikan.",
        options=['total_claim_amount','policy_annual_premium']
    )
    # Hitung rata-rata total_claim per kategori fraud
    avg_claim = df.groupby('fraud_reported')[kolom].mean().reset_index()

    # Plot
    fig=plt.figure(figsize=(5,4))
    plt.bar(avg_claim['fraud_reported'], avg_claim[kolom], color=['skyblue', 'salmon'])
    plt.xticks([0, 1], ['Bukan Fraud', 'Fraud'])
    plt.xlabel('Kategori')
    plt.ylabel(f'Rata-rata {kolom}')
    plt.title(f'Rata-rata {kolom} untuk Fraud dan Bukan Fraud')
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()
    st.pyplot(fig)

    if kolom == 'total_claim_amount':
        st.markdown('Grafik diatas memberi informasi bahwa ajuan fraud memiliki total claim yang lebih besar dari ajuan bukan fraud. Yang berarti hal ini dapat digunakan untuk bantu mendeteksi fraud.')
    elif kolom == 'policy_annual_premium':
        st.markdown('Dari harga premi dapat dilihat sama rata. sehingga dapat dipastikan tidak terlalu mempengaruhi.')

if __name__ == '__main__':
    run()