import pandas as pd
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Synthetic Data Generation (replace with actual data loading)
def generate_synthetic_data(num_samples=100):
    data = []
    genres = ['Pop', 'Rock', 'Classical', 'Electronic']
    for i in range(num_samples):
        genre = np.random.choice(genres)
        # Simulate audio features (replace with actual feature extraction)
        mfcc_mean = np.random.normal(loc=0, scale=1) if genre != 'Classical' else np.random.normal(loc=-2, scale=0.5)
        mfcc_std = np.random.normal(loc=1, scale=0.2)
        chroma_mean = np.random.normal(loc=0.5, scale=0.1) if genre != 'Electronic' else np.random.normal(loc=0.8, scale=0.1)
        chroma_std = np.random.normal(loc=0.1, scale=0.05)
        tempo = np.random.normal(loc=120, scale=10) if genre != 'Classical' else np.random.normal(loc=90, scale=5)
        data.append([mfcc_mean, mfcc_std, chroma_mean, chroma_std, tempo, genre])
    df = pd.DataFrame(data, columns=['mfcc_mean', 'mfcc_std', 'chroma_mean', 'chroma_std', 'tempo', 'genre'])
    return df

# Load data (replace with your actual data loading)
df = generate_synthetic_data(num_samples=200)

# Data Preprocessing
X = df[['mfcc_mean', 'mfcc_std', 'chroma_mean', 'chroma_std', 'tempo']]
y = df['genre']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training (Naive Bayes)
model = GaussianNB()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))

# Example prediction
example = np.array([0.5, 0.8, 0.6, 0.1, 125]).reshape(1, -1)
example_scaled = scaler.transform(example)
prediction = model.predict(example_scaled)
print(f"Example prediction: {prediction[0]}")

# Visualization (optional, requires more sophisticated feature extraction)
# Example: Plotting MFCCs (requires actual audio data and librosa)
# def plot_mfccs(audio_path):
#     y, sr = librosa.load(audio_path)
#     mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=10)
#     librosa.display.specshow(mfccs, sr=sr, x_axis='time')
#     plt.colorbar()
#     plt.title('MFCC')
#     plt.show()

# Example usage (replace with your audio file path)
# plot_mfccs('path/to/your/audio.wav')