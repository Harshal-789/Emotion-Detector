"""
data_loader.py — Load the dair-ai/emotion dataset from HuggingFace.
6 balanced emotion classes: sadness, joy, love, anger, fear, surprise.
"""

import pandas as pd
from datasets import load_dataset


# Label mapping for the dair-ai/emotion dataset
EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


def load_emotion_data(max_samples=None):
    """
    Loads the dair-ai/emotion dataset (split version).
    Returns train/val/test DataFrames and class names.

    Returns:
        df_train, df_val, df_test, class_names
    """
    print("[Data] Loading dair-ai/emotion dataset from HuggingFace...")
    dataset = load_dataset("dair-ai/emotion", "split")

    class_names = [EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))]
    print(f"[Data] Class names ({len(class_names)}): {class_names}")

    dfs = {}
    for split_name, hf_split in [("train", "train"), ("validation", "validation"), ("test", "test")]:
        split = dataset[hf_split]
        df = pd.DataFrame({"text": split["text"], "label": split["label"]})
        dfs[split_name] = df

    # Limit samples if needed
    if max_samples and len(dfs["train"]) > max_samples:
        dfs["train"] = dfs["train"].sample(n=max_samples, random_state=42).reset_index(drop=True)

    for key in dfs:
        print(f"[Data] {key}: {len(dfs[key])} samples")
        print(f"        Distribution: {dict(dfs[key]['label'].value_counts().sort_index())}")

    return dfs["train"], dfs["validation"], dfs["test"], class_names


if __name__ == "__main__":
    df_train, df_val, df_test, class_names = load_emotion_data()
    print("\nSample data:")
    print(df_train.head(10))
