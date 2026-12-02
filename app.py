"""Streamlit demo for the published Hugging Face NER checkpoint."""

import streamlit as st
from transformers import pipeline

DEFAULT_MODEL_ID = "STBaloch/distilbert-multinerd-ner"

@st.cache_resource(show_spinner="Loading the NER model from Hugging Face…")
def load_ner_pipeline(model_id: str):
    return pipeline("token-classification", model=model_id, tokenizer=model_id, aggregation_strategy="simple")

st.set_page_config(page_title="Company NER Demo", page_icon="🔎", layout="wide")
st.title("Company Named Entity Recognition")
st.write("Extract people, organizations, locations, dates/times, and other named entities from a text sample using a fine-tuned Hugging Face transformer.")
with st.sidebar:
    st.header("Model settings")
    model_id = st.text_input("Hugging Face model repository", value=DEFAULT_MODEL_ID)
    min_score = st.slider("Minimum confidence", min_value=0.0, max_value=1.0, value=0.50, step=0.05)
    st.caption("The model and tokenizer are downloaded from the public Hugging Face Hub on first use.")
text = st.text_area("Text to analyze", value="On March 14, 2025, Amina Khan from OpenAI met the team in London.", height=180, placeholder="Paste a customer message, report, email, or support request…")
if st.button("Extract entities", type="primary", disabled=not text.strip()):
    try:
        ner = load_ner_pipeline(model_id.strip())
        with st.spinner("Analyzing text…"):
            entities = [item for item in ner(text) if item["score"] >= min_score]
        if not entities:
            st.info("No entities met the selected confidence threshold.")
        else:
            st.subheader(f"Found {len(entities)} entities")
            rows = [{"Entity": x["word"], "Type": x["entity_group"], "Confidence": round(float(x["score"]), 4), "Start": x["start"], "End": x["end"]} for x in entities]
            st.dataframe(rows, hide_index=True, use_container_width=True)
            import pandas as pd
            st.download_button("Download results as CSV", data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"), file_name="ner_entities.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Could not load or run the model: {exc}")
        st.caption("Check the model ID and your network connection, then try again.")
st.divider()
st.caption("Coursework demonstration. The underlying MultiNERD dataset is CC BY-NC-SA 4.0; this model is intended for non-commercial use unless you obtain other permissions. Evaluate it on representative company data before any deployment.")
