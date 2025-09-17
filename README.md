# The Mindful Mentor

A Streamlit-based AI-powered journaling and emotional analysis app.

## Features

- **Emotion Detection:** Uses a HuggingFace transformer model to analyze journal entries and chat messages for emotional tone (joy, sadness, anger, fear, neutral, etc.).
- **Personalized Recommendations:** Provides tips, quotes, meditations, and uplifting links based on your detected mood using a custom recommendations library.
- **Multi-language Support:** Works in English and Kannada, with tailored recommendations for each language.
- **Journal Mode:** Write and analyze your thoughts, get instant feedback and recommendations.
- **Chat Mode:** Chat with an empathetic bot that responds to your emotional state and provides summaries and trends.{in progress}
- **Summary Analysis:** View summaries and emotion trends from your journal and chat history, with visualizations.

## How It Works

1. **Write or Chat:** Enter your thoughts in Journal Mode or Chat Mode.(still under progress)
2. **Analyze:** The app detects your dominant emotion and confidence score using a transformer model.
3. **Get Recommendations:** Based on your mood, receive relevant tips, quotes, and resources.
4. **Visualize:** See emotion breakdowns and trends with charts.
5. **Review Summaries:** Access summaries and emotion statistics in the Summary Analysis page.

## Technologies Used

- [Streamlit](https://streamlit.io/) for the web interface
- [Transformers](https://huggingface.co/transformers/) for emotion classification
- [Matplotlib](https://matplotlib.org/) and [Pandas](https://pandas.pydata.org/) for data visualization

## Setup

1. Install dependencies:
   ```powershell
   pip install streamlit transformers pandas matplotlib
   ```
2. Run the app:
   ```powershell
   streamlit run app.py
   ```

## File Structure

- `app.py` — Main application code
- `README.md` — Project documentation

## Customization

- The recommendations library can be extended in `app.py` to add more tips, quotes, and resources for each mood.
- Model and language support can be expanded as needed.

## License

MIT License

*Created with ❤️ for mindful journaling and emotional well-being.*
