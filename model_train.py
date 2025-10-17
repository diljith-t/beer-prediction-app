import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import joblib

df = pd.read_csv("beer-servings.csv")

print("Columns:", df.columns)

num_cols = df.select_dtypes(include=['float64', 'int64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

if 'continent' not in df.columns and 'Continent' not in df.columns:
    df['Continent'] = 'Unknown'

df.columns = df.columns.str.strip().str.lower()

le_country = LabelEncoder()
le_continent = LabelEncoder()
df['country'] = le_country.fit_transform(df['country'])
df['continent'] = le_continent.fit_transform(df['continent'])

X = df[['country', 'beer_servings', 'spirit_servings', 'wine_servings', 'continent']]
y = df['total_litres_of_pure_alcohol']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_r2 = r2_score(y_test, lr.predict(X_test))

rf = RandomForestRegressor(random_state=42)
params = {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
grid = GridSearchCV(rf, params, scoring='r2', cv=3)
grid.fit(X_train, y_train)
best_model = grid.best_estimator_
rf_r2 = r2_score(y_test, best_model.predict(X_test))

print("\nLinear Regression R2:", round(lr_r2, 3))
print("Random Forest R2:", round(rf_r2, 3))
print("Best Parameters:", grid.best_params_)

final_model = best_model if rf_r2 > lr_r2 else lr

joblib.dump(final_model, "model_train.pkl")
joblib.dump(le_country, "country_encoder.pkl")
joblib.dump(le_continent, "continent_encoder.pkl")

print("\n Model trained and saved successfully!")
