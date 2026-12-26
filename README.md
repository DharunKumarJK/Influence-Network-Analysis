# Influence Network Analysis (INA)

A local Flask prototype for analysing YouTube creator/video interaction data.

## Run on Windows

1. Open PowerShell in this folder.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Start the app with `python app.py` and open http://127.0.0.1:5000.

## CSV format

Required columns: `creator, video_title, views, likes, comments, shares, subscribers`.
Optional columns: `comment_text, collaborated_with`.

A synthetic `sample_data.csv` is included for demonstration; it is not real YouTube data.

## Research limitations

- The graph links creators to titles in the uploaded table. It does not prove collaboration or causal influence.
- Degree, betweenness and PageRank describe the constructed graph's structure.
- Sentiment uses a starter keyword lexicon, not a validated NLP model.
- The Random Forest uses a simple holdout split and should not be treated as research-grade evaluation without stronger validation.
- YouTube API access and live scraping are not included. Upload data you are permitted to use.
- The Global YouTube Statistics source is channel-level; its `Title` field is not an individual video title, and it lacks likes, comments, shares and actual comment text. Those measures cannot be inferred from that dataset.
