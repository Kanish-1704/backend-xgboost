from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import uvicorn
from google import genai
import json
import shap
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration - USE YOUR AIza... KEY
GEMINI_API_KEY = "AIzaSyBsEU_C5KoXADzbg4q-4QW5xsbvGpwqsDo"
client = genai.Client(api_key=GEMINI_API_KEY)

FEATURE_LABELS = [
    "Age", "Gender", "Marital Status", "Loan Amount", 
    "Dependents", "Existing Loans", "Employment Status", 
    "Income", "Loan-Income Ratio", "Credit Utilization"
]

try:
    model = joblib.load('xgboost_model.pkl')
    explainer = shap.TreeExplainer(model)
    print("✅ Model & SHAP Explainer loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model/SHAP: {e}")

@app.post("/predict")
def predict(data: dict):
    try:
        # Match keys from frontend encodeFormData
        income = float(data.get('income', 0))
        loan_amount = float(data.get('loan_amount', 0))
        credit_score = int(data.get('credit_score', 600))
        
        features_list = [
            int(data.get('age', 0)),
            int(data.get('gender', 0)),
            int(data.get('marital_status', 0)),
            loan_amount,
            int(data.get('dependents', 0)),
            int(data.get('existing_loans', 0)),
            int(data.get('employment_status', 0)),
            income,
            loan_amount / (income + 1),
            0.35 
        ]
        features = np.array([features_list])
        base_prob = model.predict_proba(features)[0][1]
        
        # SHAP calculation
        shap_values = explainer.shap_values(features)
        vals = shap_values[0] if isinstance(shap_values, list) else shap_values
        
        raw_shap_data = []
        for i, val in enumerate(vals[0]):
            raw_shap_data.append({
                "feature": FEATURE_LABELS[i],
                "impact": float(val)
            })
        
        sorted_shap = sorted(raw_shap_data, key=lambda x: abs(x['impact']), reverse=True)[:5]
        
        # Probability Adjustment
        multiplier = 1.0
        if credit_score < 600: multiplier = 0.75
        elif credit_score > 750: multiplier = 1.15
        
        final_prob = min(max(base_prob * multiplier, 0), 1)
        decision = "Approved" if final_prob >= 0.62 else "Rejected"

        return {
            "probability": round(float(final_prob), 4), 
            "decision": decision,
            "shap_values": sorted_shap
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
async def explain_rejection(request: dict):
    income = request.get("income", 0)
    loan = request.get("loan_amount", 0)
    score = request.get("credit_score", 0)
    prob = request.get("probability", 0)

    prompt = f"""
    Explain this loan rejection: Income ${income}, Loan ${loan}, Score {score}, Risk {prob}.
    Provide 3 'reasons' and 3 'improvements'.
    Return ONLY JSON: {{"reasons": [], "improvements": []}}
    """

    try:
        # Use 1.5-flash as it has the highest availability
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        
        if not response.text:
            raise ValueError("Gemini returned an empty response")

        match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if match:
            return json.loads(match.group())
        
        raise ValueError("AI response did not contain JSON")

    except Exception as e:
        # LOOK AT YOUR TERMINAL/COMMAND PROMPT - The error will print there!
        print(f"--- GEMINI ERROR LOG ---")
        print(f"Error Type: {type(e).__name__}")
        print(f"Error Message: {str(e)}")
        print(f"------------------------")
        
        # This is the fallback you are currently seeing
        return {
            "reasons": [
                f"Income-to-Loan ratio imbalance (${income} vs ${loan})",
                "Credit score below required tier",
                "High risk probability detected"
            ],
            "improvements": [
                "Lower loan request amount",
                "Wait 6 months to boost credit score",
                "Apply with a secondary guarantor"
            ]
        }
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)