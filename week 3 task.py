import pandas as pd
import numpy as np
import re

# Load raw dataset
df = pd.read_csv("raw_posts.csv")

# Make sure the text column exists and handle missing values
df["post_text"] = df["post_text"].fillna("").astype(str)

# Remove duplicate posts
df = df.drop_duplicates(subset=["post_text"])

# Remove links
def remove_links(text):
    return re.sub(r"https?://\S+|www\.\S+", "", text)

# Remove HTML tags
def remove_html(text):
    return re.sub(r"<[^>]+>", "", text)

# Remove emojis and unwanted Unicode symbols
def remove_emojis(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F300-\U0001FAFF"
        "\U00002700-\U000027BF"
        "\U0001F1E6-\U0001F1FF"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub("", text)

# Normalize text
def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Apply cleaning steps
df["post_text"] = df["post_text"].apply(remove_links)
df["post_text"] = df["post_text"].apply(remove_html)
df["post_text"] = df["post_text"].apply(remove_emojis)
df["post_text"] = df["post_text"].apply(normalize_text)

# Remove extremely short posts
df = df[df["post_text"].str.len() >= 10]

# Example text features
df["text_length"] = df["post_text"].str.len()
df["word_count"] = df["post_text"].str.split().str.len()

# Reset index
df = df.reset_index(drop=True)

# Save clean dataset
df.to_csv("cleaned_posts.csv", index=False)

print("Cleaning completed successfully.")
print(df.head())