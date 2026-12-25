from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
root = Path(__file__).resolve().parent
# Compact inference: retain every tree and its original leaf probabilities.
import numpy as np
from threading import Lock
preprocessor = joblib.load(root / 'preprocessor.joblib')
classes = np.array(['Good', 'Poor', 'Standard'])
lock = Lock()

def predict(frame):
    x = np.asarray(preprocessor.transform(frame), dtype=np.float32)[0]
    total = np.zeros(3, dtype=np.float64)
    with lock:
        for k in range(4):
            with np.load(root / f'forest{k}.npz', allow_pickle=False) as archive:
                for i in range(k*25, (k+1)*25):
                    nodes = archive[f'n{i}']
                    thresholds = archive[f't{i}']
                    j = 0
                    while nodes[j, 0] != -1:
                        left, right, feature, missing = nodes[j]
                        v = x[feature]
                        j = left if (missing if np.isnan(v) else v <= thresholds[j]) else right
                    total += archive[f'v{i}'][j]
    return classes[np.argmax(total)]

bounds = {
    'Annual_Income':(0,300000), 'Monthly_Inhand_Salary':(0,30000),
    'Num_Bank_Accounts':(0,20), 'Num_Credit_Card':(0,20),
    'Interest_Rate':(0,100), 'Num_of_Loan':(0,20),
    'Delay_from_due_date':(-30,180), 'Num_of_Delayed_Payment':(0,50),
    'Changed_Credit_Limit':(-100,100), 'Num_Credit_Inquiries':(0,50),
    'Outstanding_Debt':(0,100000), 'Credit_Utilization_Ratio':(0,100),
    'Total_EMI_per_month':(0,3000), 'Amount_invested_monthly':(0,9999),
    'Monthly_Balance':(-10000,100000)
}
cats = ['Credit_Mix','Payment_of_Min_Amount','Payment_Behaviour']
bounds['History_months'] = (0,1200)
choices = dict(zip(cats,preprocessor.named_transformers_['category'].categories_))
defaults = dict(zip(bounds,[48000,3500,4,5,12,2,10,4,6,3,1250,30,180,120,420,108]))
defaults.update(Credit_Mix='Standard',Payment_of_Min_Amount='No',
                Payment_Behaviour='Low_spent_Medium_value_payments')
counts = {c for c in bounds if c.startswith('Num_')} | {'History_months','Delay_from_due_date'}

@app.get('/health')
def health():
    return {'status':'ok'}

@app.route('/', methods=['GET','POST'])
def home():
    values = defaults if request.method=='GET' else request.form
    result = error = None
    if request.method=='POST':
        row = {}
        try:
            for key,(lo,hi) in bounds.items():
                v = float(values.get(key,''))
                if not lo <= v <= hi or (key in counts and not v.is_integer()):
                    raise ValueError
                row[key] = v
            for key, options in choices.items():
                if values.get(key) not in options:
                    raise ValueError
                row[key] = values[key]
        except ValueError:
            error = 'Check the entry for ' + key.replace('_',' ')
        else:
            income = row['Annual_Income']
            row['Debt_to_income'] = row['Outstanding_Debt']/income if income else float('nan')
            result = predict(pd.DataFrame([row],columns=preprocessor.feature_names_in_))
    return render_template_string(page, bounds=bounds, choices=choices, values=values,
                                  counts=counts, result=result, error=error), 400 if error else 200

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Credit score lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff4f4;color:#132f40;font:16px/1.5 system-ui}
main{max-width:960px;margin:auto;padding:4%}small{font-weight:700;color:#076959;letter-spacing:2px}
h1{font-size:clamp(28px,5vw,46px);letter-spacing:-1.5px;margin:8px 0}p{color:#455a67}
form,aside{padding:24px;border-radius:18px;background:white;margin:20px 0}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:18px}
label{font-size:14px;font-weight:600}input,select{display:block;width:100%;font:inherit;font-weight:400;padding:11px;border:1px solid #b4c7cc;border-radius:8px;margin-top:5px;background:#f8fbfa}
button,aside{background:#096657;color:white;font-weight:700}button{padding:14px 22px;border:0;border-radius:10px;font-size:16px;cursor:pointer;margin:24px 15px 0 0}
aside{font-size:22px}a{color:#096657}h2{font-size:18px;margin-top:0}
</style><main><small>FINAL ASSIGNMENT 01 / RANDOM FOREST</small>
<h1>Credit score lab</h1>
<p>Try the sample profile or edit the fields. Use fictional data only. This academic demo is unsuitable for lending decisions.</p>
{% if result %}<aside role="status">Predicted bracket · {{result}}</aside>{% endif %}
{% if error %}<aside role="alert">{{error}}</aside>{% endif %}
<form method="post"><h2>Monthly customer profile</h2>
<p>Use the same currency throughout. Enter rates as percentages and credit history in months.</p>
<section>
{% for k,limits in bounds.items() %}<label>{{ k.replace('_',' ') }}
<input required type="number" name="{{k}}" value="{{values.get(k,'')}}" min="{{limits[0]}}" max="{{limits[1]}}" step="{{1 if k in counts else 'any'}}"></label>{% endfor %}
{% for k,options in choices.items() %}<label>{{k.replace('_',' ')}}<select name="{{k}}">
{% for option in options %}<option value="{{option}}" {% if values.get(k)==option %}selected{% endif %}>{{option.replace('_',' ')}}</option>{% endfor %}
</select></label>{% endfor %}</section>
<button>Predict credit score</button><a href="/">Reset sample</a></form></main></html>"""

if __name__ == '__main__':
    app.run(host='127.0.0.1',port=5000)
