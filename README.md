# Company NER Demo

A Streamlit application that extracts named entities from text using the fine-tuned DistilBERT token-classification model published on Hugging Face. Use it with customer messages, reports, email, and support requests. The app displays entity text, type, confidence, and character offsets, with CSV export.

## Run locally

Requires Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit. The app downloads the model and tokenizer on first use, so an internet connection is required. Change the model repository in the sidebar if needed.

## Model

- Hugging Face repo: [STBaloch/distilbert-multinerd-ner](https://huggingface.co/STBaloch/distilbert-multinerd-ner)
- Base model: distilbert/distilbert-base-cased
- English MultiNERD subset: 10,000 training examples; 2,000 each for validation and test
- Test entity F1: 0.887; precision: 0.883; recall: 0.891; token accuracy: 0.983

This is a limited coursework run. The example detects a person, organization, and location but misses its date; evaluate TIME and performance on representative company text before deployment.

## License and intended use

The training dataset, [Babelscape/MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd), is licensed CC BY-NC-SA 4.0. The published checkpoint carries that dataset-derived license. This project is for non-commercial coursework use; obtain appropriate permissions before commercial use. Review the model card and dataset terms before deployment.

## Files

- `app.py` — Streamlit NER interface
- `requirements.txt` — Python dependencies
