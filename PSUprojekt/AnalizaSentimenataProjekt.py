import pandas as pd
import os
from sklearn.utils import class_weight
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import zipfile 
import urllib.request 

raw_dataset = load_dataset("tweet_eval", "sentiment")

df_train = pd.DataFrame(raw_dataset['train'])
df_val = pd.DataFrame(raw_dataset['validation'])
df_test = pd.DataFrame(raw_dataset['test'])

df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
df_all = df_all.dropna(subset=['text', 'label'])

def mapiranjeSentimenta(vrijednost):
    if vrijednost == 0:
        return 'Negativan'
    elif vrijednost == 1:
        return 'Neutralan'
    else:
        return 'Pozitivan'
        
df_all['sentiment'] = df_all['label'].apply(mapiranjeSentimenta)

df_uzorak = df_all.sample(n=40000, random_state=42)

X = df_uzorak['text']
Y = df_uzorak['label']

X_train_raw, X_test_raw, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=15000, stop_words='english', ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train_raw)
X_test_tfidf = vectorizer.transform(X_test_raw)

max_rijeci = 15000
max_duljina = 280

embedding_dim = 100 

tokenizer = Tokenizer(num_words=max_rijeci)
tokenizer.fit_on_texts(X_train_raw)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_raw), maxlen=max_duljina)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_raw), maxlen=max_duljina)

glove_file = 'glove.6B.100d.txt' 

if not os.path.exists(glove_file):  
    print("\nPreuzimanje GloVe embeddings...\n")
    url = 'https://nlp.stanford.edu/data/glove.6B.zip'
    zip_path = 'glove.6B.zip'
    urllib.request.urlretrieve(url, zip_path)
    print("Otpakiravanje datoteke...\n")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall('.')
    os.remove(zip_path)

print("Ucitavanje GloVe u memoriju...\n") 
embeddings_index = {} 
with open(glove_file, encoding='utf-8') as f: 
    for line in f:
        values = line.split()
        word = values[0]
        coefs =np.asarray(values[1:], dtype='float32')
        embeddings_index[word] = coefs

word_index = tokenizer.word_index 
embedding_matrix = np.zeros((max_rijeci, embedding_dim)) 
for word, i in word_index.items(): 
    if i < max_rijeci:
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector

keras_model = Sequential([
    Embedding(input_dim=max_rijeci, output_dim=embedding_dim, weights=[embedding_matrix], trainable=True),
    SpatialDropout1D(0.2),
    Bidirectional(LSTM(64, return_sequences=True)),
    Bidirectional(LSTM(32, return_sequences=False)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
    ])

finiji_adam = Adam(learning_rate=0.0005)
keras_model.compile(optimizer=finiji_adam, loss='sparse_categorical_crossentropy', metrics=['accuracy'])


modeli = {
        "Logisticka regresija": LogisticRegression(max_iter=1000),
        "KNN (K najblizih susjeda)": KNeighborsClassifier(n_neighbors=5),
        "Neuronska mreža (Keras + Embeddings)": keras_model
}

rezultati = {}
oznake = ['Negativan', 'Neutralan', 'Pozitivan']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Matrica zabune: ', fontsize=16, fontweight='bold')

for idx, (ime_modela, model) in enumerate(modeli.items()):
    if ime_modela == "Neuronska mreža (Keras + Embeddings)":
        print(f"\nTreniranje modela: {ime_modela}")
        rani_prekid = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
        smanji_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=0.00001, verbose=1)

        tezine_niz = compute_class_weight(class_weight='balanced', classes=np.unique(Y_train), y=Y_train) 
        tezine_klase = {i: tezine_niz[i] for i in range(len(tezine_niz))} 
        print(f"Tezime klase: {tezine_klase}")

        model.fit(X_train_seq, Y_train, 
                  epochs=15, 
                  batch_size=64, 
                  validation_split=0.1, 
                  callbacks=[rani_prekid, smanji_lr],
                  class_weight=tezine_klase, 
                  verbose=1)
        
        Y_pred_vjerojatnost =  model.predict(X_test_seq)
        Y_pred = np.argmax(Y_pred_vjerojatnost, axis=1)
    else:
        model.fit(X_train_tfidf, Y_train)
        Y_pred = model.predict(X_test_tfidf)

    tocnost = accuracy_score(Y_test, Y_pred)
    preciznost = precision_score(Y_test, Y_pred, average='weighted', zero_division=0)
    odziv = recall_score(Y_test, Y_pred, average='weighted', zero_division=0)

    rezultati[ime_modela] = {
        'Tocnost': tocnost,
        'Preciznost': preciznost,
        'Odziv': odziv
        }

    print(f"\n[{ime_modela}] Rezultati:\n")
    print(f"*Tocnost: {tocnost*100:.2f}%")
    print(f"*Preciznost: {preciznost*100:.2f}%")
    print(f"*Odziv: {odziv*100:.2f}%")

    cm = confusion_matrix(Y_test, Y_pred, labels=[0, 1, 2])
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', ax=axes[idx], xticklabels=oznake, yticklabels=oznake)
    axes[idx].set_title(ime_modela, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Model predvidio')
    axes[idx].set_ylabel('Stvarno stanje')

plt.tight_layout()
plt.show()

df_rezultati = pd.DataFrame(rezultati).T

ax = df_rezultati.plot(kind='bar', figsize=(12, 7), width=0.8)
plt.title('Usporedba rezultat modela na datasetu TweetEval', fontsize=14, fontweight='bold')
plt.xlabel('Modeli', fontsize=12)
plt.ylabel('Vrijednosti metrike (0.0 - 1.0)', fontsize=12)
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(loc='lower right', fontsize=11)

for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}", (p.get_x()+ p.get_width() / 2., p.get_height() + 0.02), ha='center', va='center', 
                fontsize=9, color='black', fontweight='bold')

plt.tight_layout()
plt.show()

import pickle

keras_model.save('sentiment_model.keras')
with open('tokenizer.pickle', 'wb') as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)

with open('vectorizer.pickle', 'wb') as f:
    pickle.dump(vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)

with open('log_reg.pickle', 'wb') as f:
    pickle.dump(modeli["Logisticka regresija"], f, protocol=pickle.HIGHEST_PROTOCOL)

with open('knn.pickle', 'wb') as f:
    pickle.dump(modeli["KNN (K najblizih susjeda)"], f, protocol=pickle.HIGHEST_PROTOCOL)

