"""Interactive companion for the original mentorship notebooks."""
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data_Analysis_Projects"
GIT = "https://github.com/TuhidKhan/Six-Month_Mentorship_Program_Weekly_project"
PROJECTS = {
    "student-performance": "Student Performance Analysis",
    "superstore-sales": "Superstore Sales and Profit",
    "nyc-taxi": "NYC Taxi Trip Analysis",
    "house-price-analysis": "House Price Analysis",
    "heart-data-analysis": "Heart Disease Data Analysis",
    "heart-classification": "Heart Disease Classification",
    "employee-attrition": "Employee Attrition Models",
    "healthcare-costs": "Healthcare Cost Prediction",
    "segmentation-bank-marketing": "Customer Segmentation & Bank Marketing",
    "rice-leaves-sentiment": "Rice Leaves & Review Sentiment",
    "climate-transfer-learning": "Climate Forecasting & Transfer Learning",
}

st.set_page_config(page_title="Data studio · Tuhid Khan", layout="wide")
st.markdown("""<style>
.stMainBlockContainer {max-width:1200px;padding-top:3.8rem;padding-bottom:2rem}
h1,h2,h3 {letter-spacing:-.035em;color:#101828}
h1 {font-size:clamp(1.65rem,4vw,2.5rem)!important}
[data-testid=stMetric], [data-testid=stPlotlyChart], [data-testid=stForm] {
background:white;border:1px solid #e4e7ec;border-radius:16px;padding:1rem;
box-shadow:0 4px 14px #15254b07}
[data-testid=stMetricValue]{color:#101828;font-weight:600;font-size:1.65rem}
[data-testid=stSidebar]{background:#fff;border-right:1px solid #e4e7ec}
.stButton button {border-radius:10px;font-weight:600}
</style>""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def data(file):
    return pd.read_csv(DATA / file,encoding="latin1" if file.startswith("Superstore") else "utf8")

def kpis(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value)

def plot(fig,title):
    fig.update_layout(title=dict(text=title,font_size=16),height=360,margin=dict(l=16,r=18,t=62,b=25),
                      paper_bgcolor="white",plot_bgcolor="white",font_color="#475467",
                      colorway=["#345BEB","#149B89","#DB8339","#6746BF","#526278"])
    fig.update_yaxes(gridcolor="#eef1f7")
    st.plotly_chart(fig,width="stretch",theme=None,config={"displaylogo":False})

def export(df):
    with st.expander("Explore filtered records"):
        st.dataframe(df.head(500),hide_index=True,width="stretch")
        st.caption("First 500 rows shown. The download includes the entire selection.")
        st.download_button("Download filtered CSV",df.to_csv(index=False).encode(),slug+".csv","text/csv")

def reset():
    current=st.session_state.get("chosen")
    st.session_state.clear()
    if current: st.session_state["chosen"]=current

def dates(df,key):
    date=pd.to_datetime(df[key],format="mixed")
    lo,hi=date.min().date(),date.max().date()
    span=st.date_input("Date range",(lo,hi),min_value=lo,max_value=hi,key=slug+"date")
    if len(span)!=2:
        st.info("Select an end date to compare this period.")
        st.stop()
    return df.assign(Date=date)[date.dt.date.between(*span)].copy()

def taxi():
    notice=st.empty()
    trips=pd.DataFrame({"Minutes":[12,19,34,9,26,41],"Distance (km)":[3.1,4.8,7.1,1.4,6.7,11.8],
                        "Passengers":[1,2,1,3,2,4],"Pickup hour":[7,8,9,12,13,18]})
    with st.expander("Use your own trip data"):
        st.caption("Supply a de-identified CSV with pickup_datetime, dropoff_datetime, passenger_count and pickup/dropoff latitude and longitude. Maximum 5 MB.")
        f=st.file_uploader("Trip CSV",type="csv")
        if f:
            if f.size>5000000:
                st.warning("Choose a smaller CSV.")
                st.stop()
            t=pd.read_csv(f)
            t=t[t.pickup_latitude.between(40.5,41)&t.dropoff_latitude.between(40.5,41)&t.pickup_longitude.between(-74.3,-73.7)&t.dropoff_longitude.between(-74.3,-73.7)]
            p=pd.to_datetime(t.pickup_datetime,errors="coerce")
            d=pd.to_datetime(t.dropoff_datetime,errors="coerce")
            a,b,c,e=[np.radians(t[k]) for k in ["pickup_latitude","pickup_longitude","dropoff_latitude","dropoff_longitude"]]
            h=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((e-b)/2)**2
            trips=pd.DataFrame({"Minutes":(d-p).dt.total_seconds()/60,"Distance (km)":12742*np.arcsin(np.sqrt(h.clip(0,1))),
                                "Passengers":t.passenger_count,"Pickup hour":p.dt.hour})
            trips=trips[(trips.Minutes>0)&(trips.Passengers>0)&(trips["Distance (km)"]>0)].dropna()
    if f:
        st.caption("Using uploaded trips in this session.")
    else: notice.info("The repository has no trip CSV. Using synthetic trips for demonstration only.")
    return trips

def dashboard(i):
    if i==0:
        df=data("Student_performance.csv").drop_duplicates()
        group=["test preparation course","parental level of education","lunch"]
        values=["math score","reading score","writing score"]
    elif i==1:
        df=dates(data("Superstore_data.csv").drop(columns=["Customer Name","Customer ID","Order ID","Postal Code"]),"Order Date")
        group=["Region","Category","Segment","Sub-Category"]
        values=["Sales","Profit","Quantity"]
    elif i==2:
        df=taxi()
        group=["Passengers","Pickup hour"]
        values=["Minutes","Distance (km)"]
    elif i==3:
        df=dates(data("house_price_dataset.csv").drop(columns=["id","lat","long","zipcode"]),"date")
        group=["bedrooms","floors","waterfront","grade"]
        values=["price","sqft_living","bathrooms"]
    else:
        df=data("heart_disease_dataset.csv")
        group=["target","cp","sex"]
        values=["age","chol","trestbps","thalach","oldpeak"]
        st.caption("Coded fields follow the notebook. Explore associations in this sample only. No diagnostic use.")
    left,right=st.columns(2)
    g=left.selectbox("Group by",group)
    selected=right.multiselect("Include groups",sorted(df[g].unique().tolist()),placeholder="All groups",key=slug+g)
    if selected:
        df=df[df[g].isin(selected)]
    if df.empty:
        st.info("No records match. Reset the filters or expand the date range.")
        return
    agg="sum" if i==1 else "mean"
    kpis([("Records",f"{len(df):,}")]+[(f"{agg.title()} · {v}",f"{getattr(df[v],agg)():,.2f}") for v in values[:2]])
    metric=st.selectbox("Measure",values)
    stats=df.groupby(g,as_index=False)[metric].agg(agg).sort_values(metric,ascending=False)
    st.write(f"Highest {agg} for {metric} in this selection: **{stats.iloc[0][g]}** ({stats.iloc[0][metric]:,.2f}).")
    plot(px.bar(stats,x=g,y=metric,color=metric,color_continuous_scale=["#aabcdc","#345BEB"]),f"{agg.title()} {metric} by {g}")
    if "Date" in df:
        trend=df.set_index("Date")[metric].resample("MS").agg(agg).reset_index()
        plot(px.line(trend,x="Date",y=metric,markers=True),f"Monthly {agg} of {metric}")
    if i==2:
        method=st.radio("Scale trip measures",["Standard","Min-max"],horizontal=True)
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        scaler=StandardScaler() if method=="Standard" else MinMaxScaler()
        st.dataframe(pd.DataFrame(scaler.fit_transform(df),columns=df.columns).head(50),hide_index=True)
    if i==3 and len(df)>2:
        from sklearn.linear_model import LinearRegression
        x=df[["sqft_living","bedrooms"]]
        fit=LinearRegression().fit(x,df.price)
        plot(px.scatter(x=df.price,y=fit.predict(x),opacity=.45,labels={"x":"Recorded price","y":"Fitted price"}),"Living area and bedrooms · in-sample fit")
        with st.expander("Singular values of the feature matrix"):
            st.write(np.linalg.svd(df[["sqft_living","bedrooms","bathrooms"]],compute_uv=False))
    plot(px.histogram(df,x=metric,nbins=30,labels={"count":"Records"}),f"Distribution of {metric}")
    if len(df)>2:
        method=st.radio("Correlation",["Pearson","Spearman"],horizontal=True)
        plot(px.imshow(df[values].corr(method=method.lower()),text_auto=".2f",zmin=-1,zmax=1,
                       color_continuous_scale="RdBu_r"),method+" correlations")
    export(df)

@st.cache_resource(show_spinner="Preparing the notebook model…")
def fit(i):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler,PolynomialFeatures,LabelEncoder
    from sklearn.linear_model import LogisticRegression,Lasso
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import confusion_matrix,accuracy_score,mean_squared_error,r2_score
    from sklearn.impute import SimpleImputer,KNNImputer
    from sklearn.pipeline import make_pipeline
    file,target={5:("heart.csv","target"),6:("HR_comma_sep.csv","left"),7:("insurance.csv","charges"),8:("Mall_Customers.csv","CustomerID")}[i]
    df=data(file)
    raw=df.drop(columns=target)
    x=raw.copy()
    y=df[target]
    enc={}
    def encode(frame):
        frame=frame.copy()
        for k,e in enc.items():
            frame[k]=e.transform(frame[k])
        if i==6:
            frame.salary=frame.salary.map({"low":0,"medium":1,"high":2})
        if i==8:
            frame["Spending_Income_Ratio"]=frame.iloc[:,3]/(frame.iloc[:,2]+1)
        return frame
    if i==7:
        cols=["age","bmi","children"]
        x[cols]=SimpleImputer(strategy="mean").fit_transform(x[cols])
        x[cols]=KNNImputer().fit_transform(x[cols])
    if i==5:
        x=x.fillna(x.median())
        y=y.fillna(y.median())
    for k in {5:"sex cp fbs restecg exang slope thal",6:"",7:"sex smoker",8:"Gender"}[i].split():
        enc[k]=LabelEncoder().fit(x[k])
    x=encode(x)
    dummy={6:"Department",7:"region"}.get(i)
    if dummy:
        x=pd.get_dummies(x,columns=[dummy],drop_first=True)
    scale=StandardScaler()
    feature_names=x.columns
    def transform(one):
        z=encode(one)
        if dummy:
            z[dummy]=pd.Categorical(z[dummy],categories=sorted(raw[dummy].unique()))
            z=pd.get_dummies(z,columns=[dummy],drop_first=True)
        return scale.transform(z[feature_names])
    if i==8:
        z=scale.fit_transform(x)
        model=GaussianMixture(n_components=5,random_state=42).fit(z)
        return raw,transform,model,raw.assign(Group=model.predict(z).astype(str)),None
    if i==5:
        # Original notebook scales before splitting and does not seed the split.
        x=scale.fit_transform(x)
    a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y if i==6 else None)
    if i!=5:
        a=scale.fit_transform(a)
        b=scale.transform(b)
    if i==7:
        model=make_pipeline(PolynomialFeatures(degree=2,include_bias=False),Lasso(alpha=1,random_state=42,max_iter=10000))
    elif i==6:
        model=RandomForestClassifier(random_state=42)
    else:
        model=LogisticRegression()
    model.fit(a,c)
    pred=model.predict(b)
    if i==7:
        return raw,transform,model,pd.DataFrame({"Recorded":d,"Estimated":pred}),[r2_score(d,pred),np.sqrt(mean_squared_error(d,pred))]
    return raw,transform,model,confusion_matrix(d,pred),accuracy_score(d,pred)

LABELS={"age":"Age (years)","cp":"Chest pain code","trestbps":"Resting pressure (mmHg)","chol":"Cholesterol (mg/dL)",
"fbs":"Fasting sugar flag","restecg":"Resting ECG code","thalach":"Peak heart rate (bpm)","exang":"Exercise angina flag",
"oldpeak":"ST depression","slope":"ST slope code","ca":"Vessel count","thal":"Thal code","average_montly_hours":"Hours per month",
"number_project":"Project count","time_spend_company":"Years at company","Work_accident":"Work accident flag",
"promotion_last_5years":"Promotion in last 5 years","bmi":"BMI (kg/m²)"}

def predict(i):
    st.write({5:"Explore how a logistic classifier assigns dataset labels. Use synthetic records only. This is not a medical assessment.",
              6:"Compare a sample employee profile with historical patterns using the notebook’s random forest. Do not use it to make employment decisions.",
              7:"Estimate recorded insurance charges with polynomial features and Lasso regression. This is a dataset exercise, not a quote.",
              8:"Find the most likely of five customer groups from a Gaussian mixture model. Group numbers are identifiers, not rankings."}[i])
    raw,transform,model,result,metric=fit(i)
    st.caption("Refitted from the repository CSV because no fitted model was saved. "+("The demonstration fixes the previously random split at 42. Scaling before the split may inflate accuracy." if i==5 else "Uses the notebook’s feature preparation and seed."))
    def example():
        for k in raw:
            st.session_state[slug+k]=raw[k].iloc[1].item() if hasattr(raw[k].iloc[1],"item") else raw[k].iloc[1]
    st.button("Load example",on_click=example)
    with st.form(slug):
        cols=st.columns(3)
        values={}
        for j,k in enumerate(raw):
            w=cols[j%3]
            s=raw[k]
            label=LABELS.get(k,k.replace("_"," ").capitalize())
            if not pd.api.types.is_numeric_dtype(s) or s.nunique()<=10:
                opts=sorted(s.unique().tolist())
                values[k]=w.selectbox(label,opts,index=opts.index(s.iloc[0]),key=slug+k)
            else:
                cast=int if pd.api.types.is_integer_dtype(s) else float
                values[k]=w.number_input(label,cast(s.min()),cast(s.max()),cast(s.iloc[0]),key=slug+k)
        submit=st.form_submit_button("Predict",type="primary")
    if submit:
        row=transform(pd.DataFrame([values]))
        p=model.predict(row)[0]
        if i==7:
            st.metric("Estimated charges · dataset units",f"{p:,.2f}")
            if p<0: st.warning("This estimate is outside the meaningful range for charges.")
        elif i==8:
            st.metric("Most likely group",int(p))
            st.caption(f"Membership probability {model.predict_proba(row).max():.1%}")
        else:
            kpis([("Predicted label",int(p)),("Probability of class 1",f"{model.predict_proba(row)[0,1]:.1%}")])
            st.caption("Class 1 indicates "+("the positive target label in this dataset." if i==5 else "departure in the historical records."))
    st.subheader("Model review")
    if i==7:
        kpis([("Test R²",f"{metric[0]:.4f}"),("Test RMSE",f"{metric[1]:,.2f}")])
        plot(px.scatter(result,x="Recorded",y="Estimated"),"Held-out insurance charges")
    elif i==8:
        plot(px.scatter(result,x=result.columns[2],y=result.columns[3],color="Group",hover_data=["Age"]),"Income and spending by group")
        st.caption("The separate bank marketing network has no saved weights. Explore its observed response rates below.")
        bank=data("bank.csv")
        category=st.selectbox("Compare bank records by",["job","education","month"])
        rates=bank.assign(rate=100*(bank.deposit=="yes")).groupby(category,as_index=False).rate.mean()
        plot(px.bar(rates,x=category,y="rate",labels={"rate":"Subscriptions (%)"}),"Recorded term deposit responses")
    else:
        st.metric("Test accuracy",f"{metric:.1%}")
        plot(px.imshow(result,text_auto=True,labels={"x":"Predicted","y":"Actual"},color_continuous_scale="Blues",
                       x=["0","1"],y=["0","1"]),"Held-out records · confusion matrix")
        if i==6:
            imp=pd.DataFrame({"Field":model.feature_names_in_ if hasattr(model,"feature_names_in_") else pd.get_dummies(raw,columns=["Department"],drop_first=True).columns,"Importance":model.feature_importances_})
            plot(px.bar(imp.nlargest(7,"Importance"),x="Importance",y="Field",orientation="h"),"Random forest feature importance")

def saved(i):
    st.caption("Notebook evaluation · saved results only. Trained weights and fitted forecasts were not exported. No live inference.")
    if i==9:
        leaf=st.radio("Experiment",["Rice leaf CNN","IMDb sentiment LSTM"],horizontal=True)=="Rice leaf CNN"
        if leaf:
            kpis([("Validation accuracy","79.17%"),("Validation loss","0.6933")])
            kinds=sorted(d for d in (DATA/"rice_leaf_diseases").glob("*") if d.is_dir())
            if kinds:
                label=st.selectbox("Reference class",[d.name for d in kinds])
                files=sorted(p for p in (DATA/"rice_leaf_diseases"/label).iterdir() if p.suffix.lower()==".jpg")
                if files:
                    idx=st.number_input("Image number",1,len(files),1)
                    st.image(str(files[idx-1]),caption="Dataset label · "+label,width=520)
            else:
                st.info("Reference images are absent from this checkout.")
        else:
            kpis([("Test accuracy","84.15%"),("Test loss","0.3669")])
            import re
            review=st.text_area("Review for preprocessing","A beautiful film with a slow ending.")
            tokens=re.findall("[a-z]+",review.lower())
            st.write("Word preview",tokens[:100])
            st.caption("This preview shows lowercase words only. No sentiment is inferred.")
    else:
        df=dates(data("DailyDelhiClimateTest.csv"),"date")
        if df.empty:
            st.info("Choose a date range with observations.")
            return
        kpis([("Daily observations",len(df)),("Mean temperature",f"{df.meantemp.mean():.1f} °C")])
        plot(px.line(df,x="Date",y="meantemp",labels={"meantemp":"Mean temperature (°C)"}),"Delhi · observed daily temperatures")
        scores=pd.DataFrame({"Model":["ARIMA","SARIMA","Prophet"],"MAE":[8.767194,9.376937,2.202976],"RMSE":[10.722970,11.418123,2.685103]})
        metric=st.radio("Full test period · notebook comparison",["MAE","RMSE"],horizontal=True)
        plot(px.bar(scores,x="Model",y=metric,labels={metric:metric+" (°C)"}),"Forecast error · smaller is better")
        st.caption("The date filter changes observed temperatures only. The notebook's separate MobileNetV2 experiment recorded 90.73% test accuracy.")
        export(df)

keys=list(PROJECTS)
requested=st.query_params.get("project","")
with st.sidebar:
    st.markdown("### Data studio")
    slug=st.selectbox("Choose a project",keys,index=keys.index(requested) if requested in keys else 0,format_func=PROJECTS.get,key="chosen")
    st.button("Reset",on_click=reset,width="stretch")
    st.divider()
    st.markdown("Developed by **Tuhid Khan**")
    st.markdown(f"[Back to portfolio](https://tuhidkhan.github.io/portfolio/)  \n[GitHub repository]({GIT})  \n[LinkedIn](https://www.linkedin.com/in/tuhid-khan/)")
if requested!=slug:
    st.query_params["project"]=slug
i=keys.index(slug)
st.caption("DATA ANALYTICS" if i<5 else "MACHINE LEARNING")
st.title(PROJECTS[slug])
try:
    if i<5: dashboard(i)
    elif i<9: predict(i)
    else: saved(i)
except (ValueError,KeyError,FileNotFoundError,AttributeError,TypeError) as exc:
    st.error("Could not read the project data. Check the CSV columns, values and files, then reset.")
    import logging
    logging.getLogger(__name__).warning("Data issue in %s (%s)",slug,type(exc).__name__)

