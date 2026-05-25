import numpy as np
import pickle
import joblib
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, Rectangle
import shap
shap.initjs()
import time
from flask import Flask, request, jsonify, render_template
import base64
import io

app = Flask(__name__)
model = joblib.load('model.bz2')
survmodel = pickle.load(open('survivemodel.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # --- 1. EXTRACT ALL INPUTS ---
    gender = 1 if request.form["gender"] == "1" else 0
    SeniorCitizen = 1 if 'SeniorCitizen' in request.form else 0
    Partner = 1 if 'Partner' in request.form else 0
    Dependents = 1 if 'Dependents' in request.form else 0
    PaperlessBilling = 1 if 'PaperlessBilling' in request.form else 0
    
    MonthlyCharges = int(request.form["MonthlyCharges"])
    Tenure = int(request.form["Tenure"])
    TotalCharges = MonthlyCharges * Tenure

    PhoneService = 1 if 'PhoneService' in request.form else 0
    MultipleLines = 1 if 'MultipleLines' in request.form and PhoneService == 1 else 0

    InternetService_Fiberoptic = 0
    InternetService_No = 0
    if request.form["InternetService"] == "0":
        InternetService_No = 1
    elif request.form["InternetService"] == "2":
        InternetService_Fiberoptic = 1

    OnlineSecurity = 1 if 'OnlineSecurity' in request.form and InternetService_No == 0 else 0
    OnlineBackup = 1 if 'OnlineBackup' in request.form and InternetService_No == 0 else 0
    DeviceProtection = 1 if 'DeviceProtection' in request.form and InternetService_No == 0 else 0
    TechSupport = 1 if 'TechSupport' in request.form and InternetService_No == 0 else 0
    StreamingTV = 1 if 'StreamingTV' in request.form and InternetService_No == 0 else 0
    StreamingMovies = 1 if 'StreamingMovies' in request.form and InternetService_No == 0 else 0

    Contract_Oneyear = 0
    Contract_Twoyear = 0
    if request.form["Contract"] == "1":
        Contract_Oneyear = 1
    elif request.form["Contract"] == "2":
        Contract_Twoyear = 1

    PaymentMethod_CreditCard = 0
    PaymentMethod_ElectronicCheck = 0
    PaymentMethod_MailedCheck = 0
    if request.form["PaymentMethod"] == "1":
        PaymentMethod_CreditCard = 1
    elif request.form["PaymentMethod"] == "2":
        PaymentMethod_ElectronicCheck = 1
    elif request.form["PaymentMethod"] == "3":
        PaymentMethod_MailedCheck = 1

    features = [gender, SeniorCitizen, Partner, Dependents, Tenure, PhoneService, MultipleLines, OnlineSecurity, OnlineBackup,
       DeviceProtection, TechSupport, StreamingTV, StreamingMovies, PaperlessBilling, MonthlyCharges, TotalCharges,
       InternetService_Fiberoptic, InternetService_No, Contract_Oneyear, Contract_Twoyear,
       PaymentMethod_CreditCard, PaymentMethod_ElectronicCheck, PaymentMethod_MailedCheck]

    columns = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies','PaperlessBilling', 'MonthlyCharges', 'TotalCharges',
       'InternetService_Fiber optic', 'InternetService_No', 'Contract_One year', 'Contract_Two year',
       'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check']

    final_features = [np.array(features)]
    
    # --- 2. CORE AI PREDICTION ---
    prediction = model.predict_proba(final_features)
    output = prediction[0,1]

    # --- 3. SURVIVAL & CLTV ---
    surv_feats = np.array([gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines, OnlineSecurity, OnlineBackup,
       DeviceProtection, TechSupport, StreamingTV, StreamingMovies, PaperlessBilling, MonthlyCharges, TotalCharges,
       InternetService_Fiberoptic, InternetService_No, Contract_Oneyear,Contract_Twoyear,
       PaymentMethod_CreditCard, PaymentMethod_ElectronicCheck, PaymentMethod_MailedCheck])

    surv_feats = surv_feats.reshape(1, len(surv_feats))
    
    life = survmodel.predict_survival_function(surv_feats).reset_index()
    life.columns = ['Tenure', 'Probability']
    max_life = life.Tenure[life.Probability > 0.1].max()
    CLTV = max_life * MonthlyCharges
    
    # NEW FEATURE: Revenue at Risk
    revenue_risk = round(output * CLTV, 2)

    # --- 4. WHAT-IF SIMULATOR ---
    what_if_features = final_features[0].copy()
    what_if_text = "Customer is already optimized. Focus on general relationship building."
    
    # Check if we can save them by upgrading to a 1-year contract
    if Contract_Oneyear == 0 and Contract_Twoyear == 0:
        what_if_features[18] = 1 # Change to 1-year
        new_pred = model.predict_proba([what_if_features])[0,1]
        reduction = round((output - new_pred) * 100, 1)
        if reduction > 0:
            what_if_text = f"Actionable Insight: Upgrading this customer to a 1-Year Contract reduces their churn risk by {reduction}%."
            
    # Or check if adding Tech Support helps
    elif TechSupport == 0 and InternetService_No == 0:
        what_if_features[10] = 1 # Add tech support
        new_pred = model.predict_proba([what_if_features])[0,1]
        reduction = round((output - new_pred) * 100, 1)
        if reduction > 0:
            what_if_text = f"Actionable Insight: Offering free Tech Support reduces their churn risk by {reduction}%."

    # --- 5. INTERVENTION PROTOCOL (Replaces Email) ---
    strategy = "Standard Automated Outreach"
    offer = "No aggressive incentives needed at this time."
    talking_points = [
        "Send standard customer satisfaction survey.",
        "Ensure their current services are functioning properly."
    ]

    # Rule 1: High-value flight risk
    if output > 0.50 and CLTV > 1500:
        strategy = "High-Touch Priority Call"
        offer = f"Waive 1 month fee (${MonthlyCharges}) or offer free premium tech support."
        talking_points = [
            "Thank them for their continued loyalty.",
            "Acknowledge the high value of their current services.",
            "Use the approved offer to immediately de-escalate churn risk."
        ]
    # Rule 2: Month-to-Month risk
    elif Contract_Oneyear == 0 and Contract_Twoyear == 0:
        strategy = "Proactive Contract Upgrade"
        offer = "10% off monthly bill if they switch to a 1-Year Contract."
        talking_points = [
            "Note that their rates might fluctuate on a month-to-month plan.",
            "Explain how a 1-year contract locks in rates and saves money.",
            "Pitch the 10% discount offer to close the upgrade."
        ]
    # Rule 3: High billing fatigue
    elif MonthlyCharges > 80:
        strategy = "Billing Audit & Optimization"
        offer = "Complimentary downgrade analysis or one free premium add-on."
        talking_points = [
            "Acknowledge their premium tier status.",
            "Offer a free account audit to ensure they are getting maximum value.",
            "Suggest adding free Device Protection for peace of mind."
        ]

    # --- 6. GENERATE SHAP GRAPH ---
    explainer = joblib.load(filename="explainer.bz2")
    shap_values = explainer.shap_values(np.array(final_features))
    shap_img = io.BytesIO()
    shap.force_plot(explainer.expected_value[1], shap_values[1], columns, matplotlib=True, show=False).savefig(shap_img, bbox_inches="tight", format='png')
    shap_img.seek(0)
    shap_url = base64.b64encode(shap_img.getvalue()).decode()

    # --- 7. GAUGE PLOT GENERATOR ---
    def degree_range(n):
        start = np.linspace(0,180,n+1, endpoint=True)[0:-1]
        end = np.linspace(0,180,n+1, endpoint=True)[1::]
        mid_points = start + ((end-start)/2.)
        return np.c_[start, end], mid_points

    def rot_text(ang):
        return np.degrees(np.radians(ang) * np.pi / np.pi - np.radians(90))

    def gauge(Probability):
        labels=['LOW','MEDIUM','HIGH','EXTREME']
        colors=['#007A00','#0063BF','#FFCC00','#ED1C24'][::-1]
        gauge_img = io.BytesIO()
        fig, ax = plt.subplots()
        ang_range, mid_points = degree_range(4)
        labels = labels[::-1]

        patches = []
        for ang, c in zip(ang_range, colors):
            patches.append(Wedge((0.,0.), .4, *ang, facecolor='w', lw=2))
            patches.append(Wedge((0.,0.), .4, *ang, width=0.10, facecolor=c, lw=2, alpha=0.5))
        [ax.add_patch(p) for p in patches]

        for mid, lab in zip(mid_points, labels):
            ax.text(0.35 * np.cos(np.radians(mid)), 0.35 * np.sin(np.radians(mid)), lab, \
                horizontalalignment='center', verticalalignment='center', fontsize=14, \
                fontweight='bold', rotation = rot_text(mid))

        r = Rectangle((-0.4,-0.1),0.8,0.1, facecolor='w', lw=2)
        ax.add_patch(r)
        ax.text(0, -0.05, 'Churn Risk: ' + str(int(Probability*100)) + '%', horizontalalignment='center', \
             verticalalignment='center', fontsize=22, fontweight='bold')

        pos = (1-Probability)*180
        ax.arrow(0, 0, 0.225 * np.cos(np.radians(pos)), 0.225 * np.sin(np.radians(pos)), \
                     width=0.04, head_width=0.09, head_length=0.1, fc='k', ec='k')
        ax.add_patch(Circle((0, 0), radius=0.02, facecolor='k'))
        ax.add_patch(Circle((0, 0), radius=0.01, facecolor='w', zorder=11))

        ax.set_frame_on(False)
        ax.axes.set_xticks([])
        ax.axes.set_yticks([])
        ax.axis('equal')
        plt.tight_layout()
        plt.savefig(gauge_img, format='png')
        gauge_img.seek(0)
        return base64.b64encode(gauge_img.getvalue()).decode()

    gauge_url = gauge(Probability=output)

    return render_template('index.html', 
                           prob=round(output*100, 1), 
                           cltv=round(CLTV, 2), 
                           revenue_risk=revenue_risk,
                           what_if_text=what_if_text,
                           strategy=strategy,
                           offer=offer,
                           talking_points=talking_points,
                           url_1=gauge_url, 
                           url_2=shap_url)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)