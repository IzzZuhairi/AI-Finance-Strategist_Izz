# AIzz Finance Strategist Web App with PDF Export
# Author: Izz 

import os
import yfinance as yf
import matplotlib.pyplot as plt
import gradio as gr
from transformers import pipeline
from openai import OpenAI
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# -------------------------------
# 1. Setup API Key (OpenAI)
# -------------------------------
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY tak jumpa! Sila set di Hugging Face Secrets atau .env")

client = OpenAI(api_key=api_key)

# Sentiment pipeline
sentiment = pipeline("sentiment-analysis")


# -------------------------------
# 2. Function untuk Analysis + Report
# -------------------------------
def finance_strategy(ticker, news_list):
    # Tarik data saham
    data = yf.download(ticker, period="6mo", interval="1d")
    if data.empty:
        return " Saham tidak dijumpai.", None, None

    last_price = round(data["Close"].iloc[-1], 2)

    # Analisis sentimen berita
    sentiments = [sentiment(n)[0] for n in news_list.split("\n") if n.strip()]

    # Prompt untuk OpenAI
    prompt = f"""
    Saya ada data saham {ticker} dengan harga terakhir {last_price}.
    Sentimen berita: {sentiments}.
    Beri strategi kewangan jangka pendek (1 bulan) untuk pelabur muda.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    strategy = response.choices[0].message.content

    # Buat graf harga
    plt.figure(figsize=(10,5))
    plt.plot(data.index, data["Close"], label="Close Price", color="blue")
    plt.title(f"{ticker} Stock Price (6 bulan)")
    plt.xlabel("Tarikh")
    plt.ylabel("Harga USD")
    plt.legend()
    plt.grid(True)
    graph_path = "stock_report.png"
    plt.savefig(graph_path)
    plt.close()

    # Hasilkan teks laporan
    report = f"""
    === AIzz Finance Strategist Report ===
    Saham: {ticker}
    Harga terakhir: {last_price}
    Sentimen Berita:
    {sentiments}
    Strategi AI:
    {strategy}
    """

    # -------------------------------
    # 3. Simpan Report Jadi PDF
    # -------------------------------
    pdf_path = "finance_report.pdf"
    c = canvas.Canvas(pdf_path, pagesize=letter)
    c.setFont("Helvetica", 12)
    y = 750
    for line in report.split("\n"):
        c.drawString(50, y, line)
        y -= 20
    c.save()

    return report, graph_path, pdf_path


# -------------------------------
# 4. Gradio Interface
# -------------------------------
iface = gr.Interface(
    fn=finance_strategy,
    inputs=[
        gr.Textbox(label="Ticker Saham (contoh: AAPL, TSLA, MSFT)", value="AAPL"),
        gr.Textbox(label="Berita berkaitan saham (1 baris = 1 berita)", 
                   value="Apple stock is expected to rise after strong iPhone sales.\nInvestors worry about supply chain problems.")
    ],
    outputs=[
        gr.Textbox(label="AI Report", lines=15),
        gr.Image(label="Graf Saham"),
        gr.File(label="Download PDF Report")
    ],
    title="AIzz Finance Strategist",
    description="Masukkan ticker saham + berita, dan AI akan hasilkan strategi kewangan jangka pendek + report PDF."
)

iface.launch()
