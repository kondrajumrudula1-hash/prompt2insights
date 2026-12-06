# 📊 Prompt2Insights – From prompt to insights in seconds

Upload a CSV, ask questions in plain English, and get charts, tables and a short AI explanation. No coding needed.

Built for **PromptWars × Narayana 2026** (Theme 11: Data Analytics & Insights).

## Features
- CSV upload with preview and automatic data summary
- Chat box for questions about your data
- Gemini writes pandas + Plotly code for each question
- Code runs in a restricted namespace (only `df`, `pd`, `px`, `go`)
- Chart and table shown with a 2–3 sentence explanation
- If the generated code fails, it retries once with the error message
- The generated code is shown so you can verify it

## Tech stack
Python, Streamlit, pandas, Plotly, Google Gemini API

## Setup (Windows)
```
py -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
$env:GEMINI_API_KEY="your_key_here"
python -m streamlit run app.py
```
Get a free API key at https://aistudio.google.com. Never commit your key.

## Example questions
- Which city has the highest total sales? Show a bar chart.
- Show monthly total sales as a line chart.
- Which branch has the best average marks?

## SDG alignment
SDG 4 (Quality Education), SDG 8 (Decent Work and Economic Growth), SDG 9 (Industry, Innovation and Infrastructure)

## Note
Generated code runs in a restricted namespace. Do not use with sensitive data in a public deployment.

## Author
Mrudula Kondraju · [LinkedIn](https://www.linkedin.com/in/mrudula-kondraju-97b883356)
