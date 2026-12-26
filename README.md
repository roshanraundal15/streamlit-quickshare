# Crop price forecast (early version)

The first version of the price forecast app from Bazaar Bataye. It forecasts commodity prices by district in Maharashtra with Prophet, and asks a local Llama 2 model to explain the result.

**The current version is in [BazaarBataye](https://github.com/roshanraundal15/BazaarBataye), under `agri_predictor/`.** It uses Gemini instead of Llama 2. This repository is kept for reference.

## Built with

Python, Streamlit, Prophet, pandas, Plotly, Ollama

## Run it

```bash
git clone https://github.com/roshanraundal15/streamlit-quickshare.git
cd streamlit-quickshare
pip install -r requirements.txt
streamlit run app.py
```

The written explanation needs [Ollama](https://ollama.com) running locally with the `llama2` model. The forecast works without it.
