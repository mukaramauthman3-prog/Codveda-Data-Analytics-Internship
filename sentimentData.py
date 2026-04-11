# ============================================================
# CODVEDA INTERNSHIP - LEVEL 3, TASK 3
# Natural Language Processing — Sentiment Analysis
# Dataset: Social Media Sentiment Dataset
# ============================================================

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re                          # for cleaning text using regular expressions
import string                      # for punctuation removal

# NLTK is the Natural Language Toolkit — for text processing
import nltk
from nltk.tokenize import word_tokenize        # splits text into words
from nltk.corpus import stopwords             # common words to remove (the, is, a...)
from nltk.stem import WordNetLemmatizer       # reduces words to their base form

# TextBlob is a simple library for sentiment analysis
from textblob import TextBlob

# WordCloud creates visual word frequency images
from wordcloud import WordCloud

# Download required NLTK data (only needed the first time)
print("Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
print("✅ NLTK data downloaded")

# Set visual style
sns.set_theme(style="whitegrid")


# --- STEP 2: Load the Dataset ---
df = pd.read_csv('sentiment.csv')

print("\n" + "=" * 60)
print("LEVEL 3 - TASK 3: SENTIMENT ANALYSIS (NLP)")
print("=" * 60)
print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nSample texts:")
for i, row in df.head(5).iterrows():
    print(f"  [{row['Sentiment']}] {str(row['Text']).strip()[:70]}")


# --- STEP 3: Simplify Sentiment Labels ---
print("\n" + "=" * 60)
print("STEP 3: Simplifying Sentiment Labels")
print("=" * 60)

# The dataset has many sentiment categories (Joy, Excitement, Anger etc.)
# We group them into 3 main categories: Positive, Negative, Neutral

positive_sentiments = [
    'Positive', 'Joy', 'Excitement', 'Contentment', 'Happiness',
    'Love', 'Amusement', 'Enthusiasm', 'Gratitude', 'Hope',
    'Relief', 'Pride', 'Admiration', 'Optimism', 'Affection'
]

negative_sentiments = [
    'Negative', 'Anger', 'Sadness', 'Fear', 'Disgust',
    'Frustration', 'Disappointment', 'Anxiety', 'Guilt',
    'Shame', 'Jealousy', 'Grief', 'Contempt', 'Boredom'
]

def simplify_sentiment(label):
    label = str(label).strip()
    if any(pos in label for pos in positive_sentiments):
        return 'Positive'
    elif any(neg in label for neg in negative_sentiments):
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment_Simple'] = df['Sentiment'].apply(simplify_sentiment)

print("Simplified sentiment distribution:")
print(df['Sentiment_Simple'].value_counts())


# --- STEP 4: Text Preprocessing ---
print("\n" + "=" * 60)
print("STEP 4: Text Preprocessing")
print("=" * 60)

# Initialize the lemmatizer (reduces words to base form e.g. "running" → "run")
lemmatizer = WordNetLemmatizer()

# Get the list of English stopwords (the, is, and, a, etc.)
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Clean and preprocess a single text string.
    Steps: lowercase → remove URLs → remove punctuation
           → tokenize → remove stopwords → lemmatize
    """
    # Convert to string and lowercase everything
    text = str(text).lower()

    # Remove URLs (http://... or www...)
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove emojis and special characters (keep only letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra whitespace
    text = text.strip()

    # Tokenize: split text into individual words
    tokens = word_tokenize(text)

    # Remove stopwords and short words (less than 2 characters)
    tokens = [word for word in tokens
              if word not in stop_words and len(word) > 2]

    # Lemmatize: reduce each word to its base form
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Join tokens back into a single string
    return ' '.join(tokens)

print("Preprocessing text data...")
df['Cleaned_Text'] = df['Text'].apply(preprocess_text)

print("✅ Text preprocessing complete!")
print("\nExample — Before and After preprocessing:")
for i in range(3):
    print(f"\n  Original:  {str(df['Text'].iloc[i]).strip()[:70]}")
    print(f"  Cleaned:   {df['Cleaned_Text'].iloc[i][:70]}")


# --- STEP 5: Sentiment Analysis using TextBlob ---
print("\n" + "=" * 60)
print("STEP 5: Running Sentiment Analysis with TextBlob")
print("=" * 60)

# TextBlob analyzes text and returns:
# polarity: -1 (very negative) to +1 (very positive)
# subjectivity: 0 (objective/factual) to 1 (subjective/opinion)

def get_polarity(text):
    return TextBlob(str(text)).sentiment.polarity

def get_subjectivity(text):
    return TextBlob(str(text)).sentiment.subjectivity

def get_textblob_sentiment(polarity):
    if polarity > 0.1:
        return 'Positive'
    elif polarity < -0.1:
        return 'Negative'
    else:
        return 'Neutral'

df['Polarity'] = df['Cleaned_Text'].apply(get_polarity)
df['Subjectivity'] = df['Cleaned_Text'].apply(get_subjectivity)
df['TextBlob_Sentiment'] = df['Polarity'].apply(get_textblob_sentiment)

print("TextBlob Sentiment Results:")
print(df['TextBlob_Sentiment'].value_counts())

print(f"\nAverage polarity:     {df['Polarity'].mean():.4f}")
print(f"Average subjectivity: {df['Subjectivity'].mean():.4f}")

# Compare TextBlob predictions with original labels
print("\nComparison — Original vs TextBlob Sentiment:")
comparison = pd.crosstab(df['Sentiment_Simple'], df['TextBlob_Sentiment'])
print(comparison)


# --- STEP 6: Visualizations ---

# --- Plot 1: Sentiment Distribution (Original Labels) ---
plt.figure(figsize=(10, 6))
sentiment_counts = df['Sentiment_Simple'].value_counts()
colors = ['#2ecc71', '#e74c3c', '#3498db']
bars = plt.bar(sentiment_counts.index, sentiment_counts.values,
               color=colors, edgecolor='white', width=0.5)

# Add value labels on bars
for bar, val in zip(bars, sentiment_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
             str(val), ha='center', fontsize=12, fontweight='bold')

plt.xlabel('Sentiment', fontsize=13)
plt.ylabel('Number of Posts', fontsize=13)
plt.title('Sentiment Distribution of Social Media Posts',
          fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('sentiment_distribution.png', bbox_inches='tight')
plt.show()
print("\n✅ Chart saved: 'sentiment_distribution.png'")


# --- Plot 2: Polarity Distribution Histogram ---
plt.figure(figsize=(10, 6))
plt.hist(df['Polarity'], bins=30, color='steelblue',
         edgecolor='white', alpha=0.8)
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral (0)')
plt.axvline(x=df['Polarity'].mean(), color='green', linestyle='--',
            linewidth=2, label=f'Mean ({df["Polarity"].mean():.2f})')
plt.xlabel('Polarity Score', fontsize=13)
plt.ylabel('Frequency', fontsize=13)
plt.title('Distribution of Sentiment Polarity Scores',
          fontsize=15, fontweight='bold')
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('polarity_distribution.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'polarity_distribution.png'")


# --- Plot 3: Polarity vs Subjectivity Scatter Plot ---
plt.figure(figsize=(10, 7))
sentiment_color_map = {'Positive': '#2ecc71',
                        'Negative': '#e74c3c',
                        'Neutral': '#3498db'}
colors_scatter = df['Sentiment_Simple'].map(sentiment_color_map)

plt.scatter(df['Polarity'], df['Subjectivity'],
            c=colors_scatter, alpha=0.6, s=50, edgecolors='white')
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.xlabel('Polarity (Negative ← → Positive)', fontsize=13)
plt.ylabel('Subjectivity (Objective ← → Subjective)', fontsize=13)
plt.title('Polarity vs Subjectivity of Posts',
          fontsize=15, fontweight='bold')

# Add legend manually
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', label='Positive'),
                   Patch(facecolor='#e74c3c', label='Negative'),
                   Patch(facecolor='#3498db', label='Neutral')]
plt.legend(handles=legend_elements, fontsize=11)
plt.tight_layout()
plt.savefig('polarity_vs_subjectivity.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'polarity_vs_subjectivity.png'")


# --- Plot 4: Sentiment by Platform ---
plt.figure(figsize=(12, 6))
# Clean up platform names (remove whitespace)
df['Platform'] = df['Platform'].str.strip()
platform_sentiment = pd.crosstab(df['Platform'], df['Sentiment_Simple'])
platform_sentiment.plot(kind='bar', color=['#e74c3c', '#3498db', '#2ecc71'],
                        edgecolor='white', ax=plt.gca())
plt.xlabel('Platform', fontsize=13)
plt.ylabel('Number of Posts', fontsize=13)
plt.title('Sentiment Distribution by Platform',
          fontsize=15, fontweight='bold')
plt.xticks(rotation=0)
plt.legend(title='Sentiment', fontsize=11)
plt.tight_layout()
plt.savefig('sentiment_by_platform.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'sentiment_by_platform.png'")


# --- Plot 5: Word Clouds ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sentiments = ['Positive', 'Negative', 'Neutral']
wc_colors = ['Greens', 'Reds', 'Blues']
titles = ['Positive Posts', 'Negative Posts', 'Neutral Posts']

for i, (sentiment, cmap, title) in enumerate(zip(sentiments, wc_colors, titles)):
    # Get all text for this sentiment category
    sentiment_text = ' '.join(
        df[df['Sentiment_Simple'] == sentiment]['Cleaned_Text'].tolist()
    )

    if len(sentiment_text.strip()) > 0:
        wc = WordCloud(
            width=600, height=400,
            background_color='white',
            colormap=cmap,
            max_words=80,
            collocations=False   # avoids repeating word pairs
        ).generate(sentiment_text)

        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(title, fontsize=14, fontweight='bold')
        axes[i].axis('off')  # hide axes for word cloud
    else:
        axes[i].text(0.5, 0.5, 'No data', ha='center', va='center')
        axes[i].set_title(title)

plt.suptitle('Word Clouds by Sentiment Category',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('word_clouds.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'word_clouds.png'")


# --- STEP 7: Top Words per Sentiment ---
print("\n" + "=" * 60)
print("STEP 7: Most Frequent Words per Sentiment")
print("=" * 60)

from collections import Counter

for sentiment in ['Positive', 'Negative', 'Neutral']:
    text = ' '.join(df[df['Sentiment_Simple'] == sentiment]['Cleaned_Text'])
    words = text.split()
    top_words = Counter(words).most_common(10)
    print(f"\nTop 10 words in {sentiment} posts:")
    for word, count in top_words:
        print(f"  {word}: {count}")


# --- STEP 8: Final Summary ---
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
total = len(df)
for sentiment in ['Positive', 'Negative', 'Neutral']:
    count = (df['Sentiment_Simple'] == sentiment).sum()
    print(f"{sentiment}: {count} posts ({count/total*100:.1f}%)")

print(f"\nOverall average polarity: {df['Polarity'].mean():.4f}")
print(f"→ The dataset is overall slightly "
      f"{'positive' if df['Polarity'].mean() > 0 else 'negative'}")

print("\n✅ Task 3 - Sentiment Analysis (NLP) COMPLETE!")
print("\n5 chart files saved:")
print("  - sentiment_distribution.png")
print("  - polarity_distribution.png")
print("  - polarity_vs_subjectivity.png")
print("  - sentiment_by_platform.png")
print("  - word_clouds.png")