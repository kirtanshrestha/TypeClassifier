import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load and filter data
df = pd.read_csv('nf.csv')
df = df.dropna(subset=['listed_in', 'description'])
df = df[['type', 'country', 'release_year', 'duration', 'description', 'listed_in']]

# Clean string columns
df['country'] = df['country'].str.strip()
df['listed_in'] = df['listed_in'].str.strip()

# Genre preprocessing
df['genres'] = df['listed_in'].apply(lambda x: [genre.strip() for genre in x.split(',')])
mlb = MultiLabelBinarizer()
genre_encoded = pd.DataFrame(mlb.fit_transform(df['genres']), columns=mlb.classes_)
df = df.join(genre_encoded)

# Encode target
le = LabelEncoder()
df['type_encoded'] = le.fit_transform(df['type'])
print("Encoding for 'type':", dict(zip(le.classes_, le.transform(le.classes_))))

# Extract duration in minutes (set TV Shows to 0 instead of dropping them)
df['duration_minutes'] = df['duration'].str.extract(r'(\d+)').astype(float)
df.loc[df['type'] == 'TV Show', 'duration_minutes'] = 0  # TV Shows as 0

# Filter valid rows for modeling
df_model = df[['type_encoded', 'duration_minutes', 'release_year', 'country']].dropna()

# One-hot encode 'country'
df_model = pd.get_dummies(df_model, columns=['country'], drop_first=True)

# Check class distribution after processing
print("Class distribution:\n", df_model['type_encoded'].value_counts())

# Split into features and target
X = df_model.drop('type_encoded', axis=1)
y = df_model['type_encoded']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("Training Data:", X_train.columns)
print("Test shape:", X_test.info())

# Train logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

