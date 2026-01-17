import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertForSequenceClassification

st.set_page_config(page_title="Emotion Detection", layout="centered")
st.title("😊 Emotion Detection from Text")

@st.cache_resource
def load_model():
    model = BertForSequenceClassification.from_pretrained("./emotion_model")
    tokenizer = BertTokenizer.from_pretrained("./emotion_model")
    return model, tokenizer

model, tokenizer = load_model()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

id_to_emotion = {
    0: "Happy 😊",
    1: "Sad 😢",
    2: "Anger 😠",
    3: "Love ❤️",
    4: "Surprise 😲",
    5: "Fear 😨",
    6: "Neutral 😐"
}

text = st.text_area("Enter text:")

if st.button("Detect Emotion"):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    pred = probs.argmax()

    st.success(f"Emotion: {id_to_emotion[pred]}")
    st.write(f"Confidence: {probs[pred]:.2f}")

    fig, ax = plt.subplots()
    ax.bar(id_to_emotion.values(), probs)
    plt.xticks(rotation=45)
    st.pyplot(fig)
