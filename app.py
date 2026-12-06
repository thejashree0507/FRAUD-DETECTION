import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# --- STEP 1: LOAD AND BALANCE DATA ---
def train_model():
    df = pd.read_csv('creditcard.csv')
    
    # Separate classes
    fraud = df[df['Class'] == 1]
    safe = df[df['Class'] == 0]
    
    # Fix the "always safe" bug by balancing the data
    safe_sample = safe.sample(n=len(fraud), random_state=42)
    balanced_df = pd.concat([safe_sample, fraud])
    
    # Use features visible in your UI: Time, V1, V2, Amount
    features = ['Time', 'V1', 'V2', 'Amount']
    X = balanced_df[features]
    y = balanced_df['Class']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

# Train once when the script starts
model = train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        inputs = [[
            float(data['time']),
            float(data['v1']),
            float(data['v2']),
            float(data['amount'])
        ]]
        
        prediction = model.predict(inputs)[0]
        
        status = "Fraud Detected!" if prediction == 1 else "Transaction Verified Safe"
        return jsonify({"status": status, "class": int(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)