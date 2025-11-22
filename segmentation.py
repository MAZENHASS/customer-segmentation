import  streamlit as st
import  numpy as np
import pandas as pd
import joblib

model = joblib.load('kmeans_model.pkl')
scaler=joblib.load('scaler.pkl')

st.image(r"C:\Users\User\Desktop\OIP.webp")
col1, col2 = st.columns(2)

with col1:
    Income=st.slider("Income", 1500, 666666)
    age = st.slider("age", 19, 122)
    total_spending = st.slider("total_spending", 0,1135307)
    #st.number_input('total_spending', min_value=0, value=4000)

#    st.number_input('age',min_value= 19, max_value=122 , value=35))
   # st.number_input('Income',min_value= 1500 , max_value=666666 , value=50000)
with col2:
    NumWebPurchases = st.number_input('NumWebPurchases', min_value=0, max_value=27, value=1)

    NumCatalogPurchases = st.number_input('NumCatalogPurchases', min_value=0, max_value=28, value=1)

    NumStorePurchases = st.number_input('NumStorePurchases', min_value=0, max_value=13, value=1)

    NumDealsPurchases = st.number_input('NumDealsPurchases', min_value=0, max_value=15, value=0)

    NumWebVisitsMonth = st.number_input('NumWebVisitsMonth', min_value=0, max_value=20, value=1)

Recency=st.number_input('Recency',min_value= 0, max_value=365 , value=30)



data_input=pd.DataFrame({'Income':[Income] ,
                         'Recency': [Recency] ,
                         'NumWebPurchases':[NumWebPurchases] ,
                         'NumCatalogPurchases': [NumCatalogPurchases],
                         'NumStorePurchases': [NumStorePurchases],
                         'NumDealsPurchases':[NumDealsPurchases],
                         'total_spending': [total_spending],
                         'age':[age],
                         'NumWebVisitsMonth':[NumWebVisitsMonth]
                         } )
data_scaled= scaler.transform(data_input)
run_btn = st.button("Run Segmentation")
if run_btn :
    cluster = model.predict(data_scaled)[0]
    st.success(f"preduct segmentatioin : Cluster {cluster} \n ")
    st.write("""
     # cluster 1  high  incomes  high total_spending -->> premium \n 
     # cluster 2  very high NumWebpurchases   low Numstorepurchases  -->> digital buyers \n
     # cluster 0,3   low incomes and  total_spending     -->> budgets customers  \n
    # cluster 4  high  Numwebvisitsmonth -->> heavy website engagement  \n
    # cluster 0 low Recency -->> dormant customers """)
