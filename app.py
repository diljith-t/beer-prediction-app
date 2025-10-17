from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

app = Flask(__name__)

model = joblib.load("model_train.pkl")
le_country = joblib.load("country_encoder.pkl")
le_continent = joblib.load("continent_encoder.pkl")


@app.route('/')
def home():
    df = pd.read_csv("beer-servings.csv")  
    fig = px.bar(df, x='country', y='beer_servings', title='Beer Servings by Country')
    graph_html = fig.to_html(full_html=False)
    return render_template('index.html', graph_html=graph_html)


@app.route('/predict', methods=['POST'])
def predict():
    country = request.form['country']
    beer = float(request.form['beer'])
    spirit = float(request.form['spirit'])
    wine = float(request.form['wine'])
    continent = request.form['continent']

    country_enc = le_country.transform([country])[0]
    continent_enc = le_continent.transform([continent])[0]

    input_data = np.array([[country_enc, beer, spirit, wine, continent_enc]])
    pred = model.predict(input_data)[0]

    return render_template('result.html', prediction=round(pred, 2))

if __name__ == '__main__':
    app.run(debug=True)
