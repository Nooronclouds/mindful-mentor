
import streamlit as st
from transformers import pipeline
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------
# Recommendations Library
# ------------------------
recommendations_lib = {
    "negative": {
        "meditations": [
            {"title": "5-Minute Breathing Exercise", "url": "https://youtu.be/8TTABLdGCKI?si=RiWPtPicKkdWrKcy"},
            {"title": "Mindfulness Meditation for Stress", "url": " https://youtu.be/wE292vsJcBY?si=sYagvYzWJwNQSJ61 "},
            {"title": "Box Breathing Technique", "url": " https://youtu.be/a7uQXDkxEtM?si=JzeckxY3Va88lCgV "}
        ],
        "quotes": [
            "This too shall pass.",
            "Your present struggles are building your future strength.",
            "Even the darkest night will end, and the sun will rise."
        ],
        "tips": [
            "Pause and take 10 slow breaths before continuing your day.",
            "Step outside for 5 minutes — fresh air resets your mood.",
            "Try writing down 3 small things you’re grateful for."
        ]
    },
    "neutral": {
        "tips": [
            "Consistency is key — try journaling at the same time every day.",
            "Drink a glass of water while you write to refresh your mind.",
            "End your journal with one positive thought to carry forward."
        ],
        "quotes": [
            "Small habits build big change.",
            "Journaling is like whispering to yourself and listening at the same time.",
            "Clarity comes from writing, not from waiting."
        ]
    },
    "positive": {
        "tips": [
            "Celebrate your wins — write them down and revisit on tough days.",
            "Channel your good energy into helping a friend today.",
            "Lock in this momentum by planning one exciting goal for tomorrow."
        ],
        "quotes": [
            "Joy multiplies when shared.",
            "Keep shining — the world needs your light.",
            "Happiness is not something you postpone for the future, it’s something you design for today."
        ],
        "uplifting_links": [
            {"title": "Relaxing Music to Boost Positivity", "url": " https://youtu.be/OoSzt2Ga8Oc?si=V6TCWsj428GjANyk "},
            {"title": "Gratitude Meditation", "url": " https://youtu.be/-9KLB2HI9BI?si=dYkkI-H9Udp2sLIy "}
        ]
    }
}

# ------------------------
# Recommendation Selector
# ------------------------
def get_recommendation_from_lib(emotion):
    mood_map = {
        "joy": "positive",
        "happiness": "positive",
        "neutral": "neutral",
        "sadness": "negative",
        "anger": "negative",
        "fear": "negative",
        "disgust": "negative"
    }
    mood = mood_map.get(emotion.lower(), "neutral")
    recs = recommendations_lib[mood]
    result = ""
    if "quotes" in recs:
        result += f"**Quote:** {recs['quotes'][0]}\n"
    if "tips" in recs:
        result += f"**Tip:** {recs['tips'][0]}\n"
    if mood == "negative" and "meditations" in recs:
        med = recs["meditations"][0]
        result += f"**Meditation:** [{med['title']}]({med['url']})\n"
    if mood == "positive" and "uplifting_links" in recs:
        upl = recs["uplifting_links"][0]
        result += f"**Uplifting Link:** [{upl['title']}]({upl['url']})\n"
    return result.strip()

# ------------------------
# Load HuggingFace Model
# ------------------------
@st.cache_resource
def load_ai_model():
    emotion_classifier = pipeline(
        'text-classification',
        model='j-hartmann/emotion-english-distilroberta-base',
        top_k=None,
        device=0
    )
    return emotion_classifier

emotion_classifier = load_ai_model()

# ------------------------
# Emotion Analyzer
# ------------------------
def analyze_text(text, language="English"):
    results = emotion_classifier(text)[0]
    scores = {res["label"]: round(res["score"] * 100, 2) for res in results}
    dominant_emotion = max(scores, key=scores.get)
    confidence = scores[dominant_emotion]
    # Use recommendations_lib for English only, fallback for Kannada
    if language == "English":
        recommendation = get_recommendation_from_lib(dominant_emotion)
    else:
        kannada_recs = {
            "joy": "ನಿಮ್ಮ ಸಕಾರಾತ್ಮಕ ಚಿಂತನೆಗಳನ್ನು ಮುಂದುವರಿಸಿ ಬರೆಯಿರಿ! 🌸",
            "sadness": "10 ನಿಮಿಷ ನಡೆಯಿರಿ, ತಾಜಾ ಗಾಳಿ ಸಹಾಯ ಮಾಡುತ್ತದೆ. 🚶‍♂",
            "anger": "ಆಳವಾದ ಉಸಿರಾಟ ಮಾಡಿ, ಸ್ವಲ್ಪ ವಿರಾಮ ಪಡೆಯಿರಿ. 🧘",
            "fear": "ನೀವು ನಿಯಂತ್ರಿಸಬಹುದಾದ ವಿಷಯಗಳನ್ನು ನೆನಪಿಸಿಕೊಳ್ಳಿ. ✨",
            "neutral": "3 ಉತ್ತಮ ಸಂಗತಿಗಳನ್ನು ಬರೆಯಿರಿ, ಇದು ಧನ್ಯತೆಯನ್ನು ನೀಡುತ್ತದೆ. ✨",
        }
        recommendation = kannada_recs.get(dominant_emotion.lower(), "ಸ್ವಯಂ ಆರೈಕೆಗೆ ಸಮಯ ಕೊಡಲು ಮರೆಯಬೇಡಿ.")
    return dominant_emotion, confidence, scores, recommendation

# ------------------------
# Summary Generator
# ------------------------
def generate_summary(texts, scores_list, language="English"):
    avg_scores = {}
    for scores in scores_list:
        for emo, val in scores.items():
            avg_scores[emo] = avg_scores.get(emo, 0) + val
    for emo in avg_scores:
        avg_scores[emo] = round(avg_scores[emo] / len(scores_list), 2)

    dominant_emotion = max(avg_scores, key=avg_scores.get)

    if language == "English":
        summary = (
            f"Across your writing, the most consistent emotion detected was **{dominant_emotion}**. "
            f"Your emotional tone suggests you might be experiencing {dominant_emotion.lower()} quite often, "
            "though other emotions also appeared at times. "
            "This could indicate areas of stress or growth. "
            "Remember to balance challenges with self-care."
        )
    else:
        summary = (
            f"ನಿಮ್ಮ ಬರಹಗಳಲ್ಲಿ ಹೆಚ್ಚು ಕಾಣಿಸಿಕೊಂಡ ಭಾವನೆ **{dominant_emotion}** ಆಗಿದೆ. "
            f"ಇದು ನೀವು {dominant_emotion.lower()} ಹೆಚ್ಚು ಅನುಭವಿಸುತ್ತಿದ್ದೀರಿ ಎಂದು ತೋರಿಸುತ್ತದೆ. "
            "ಇತರ ಭಾವನೆಗಳೂ ಸಹ ಇದ್ದರೂ, ಇದು ಒತ್ತಡ ಅಥವಾ ಆತಂಕದ ಸೂಚನೆಯಾಗಿರಬಹುದು. "
            "ಸ್ವಯಂ ಆರೈಕೆಗೆ ಸಮಯ ಕೊಡಲು ಮರೆಯಬೇಡಿ."
        )

    return summary, avg_scores

# ------------------------
# App Layout
# ------------------------
st.set_page_config(page_title="The Mindful Mentor", layout="centered")

st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio("Go to", ["Journal Mode ✍️", "Chat Mode 💬", "Summary Analysis 📖"])

if "summaries" not in st.session_state:
    st.session_state.summaries = []  # Store all summaries

# ------------------------
# JOURNAL MODE
# ------------------------
if page == "Journal Mode ✍️":
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("🧠 The Mindful Mentor - Journal Mode")
    with col2:
        language = st.radio("🌐 Language", ["English", "ಕನ್ನಡ"])

    st.markdown("---")

    journal_entry = st.text_area(
        "Write your thoughts here..." if language == "English" else "ನಿಮ್ಮ ಭಾವನೆಗಳನ್ನು ಇಲ್ಲಿ ಬರೆಯಿರಿ...",
        height=200,
        placeholder="Type your journal entry..." if language == "English" else "ನಿಮ್ಮ ದಿನಚರಿಯನ್ನು ಇಲ್ಲಿ ನಮೂದಿಸಿ..."
    )

    if st.button("✨ Analyze My Thoughts"):
        if not journal_entry.strip():
            st.warning("⚠️ Please enter some text before analyzing." if language == "English" else "⚠️ ವಿಶ್ಲೇಷಿಸಲು ದಯವಿಟ್ಟು ಕೆಲವು ಪಠ್ಯವನ್ನು ನಮೂದಿಸಿ.")
        else:
            emotion, confidence, scores, recommendation = analyze_text(journal_entry, language)

            st.markdown("### 🔍 Analysis Results")
            st.success(f"**Dominant Emotion:** {emotion}  \n**Confidence:** {confidence}%")

            st.markdown("### 💡 Recommendation")
            st.info(recommendation)

            st.markdown("### 📊 Emotion Breakdown")
            fig, ax = plt.subplots()
            ax.bar(scores.keys(), scores.values())
            ax.set_ylabel("Confidence (%)" if language == "English" else "ನಂಬಿಕೆ (%)")
            ax.set_title("Detected Emotions" if language == "English" else "ಹೆಚ್ಚು ಕಂಡುಬಂದ ಭಾವನೆಗಳು")
            st.pyplot(fig)

            # Generate Summary
            summary, avg_scores = generate_summary([journal_entry], [scores], language)
            st.markdown("### 📝 Summary Analysis")
            st.write(summary)

            # Save for summary page
            st.session_state.summaries.append({"mode": "Journal", "summary": summary, "scores": avg_scores})

# ------------------------
# CHAT MODE
# ------------------------
elif page == "Chat Mode 💬":
    st.title("🧠 The Mindful Mentor - Chat Mode")
    language = st.radio("🌐 Language", ["English", "ಕನ್ನಡ"])

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_scores" not in st.session_state:
        st.session_state.chat_scores = []

    user_message = st.text_input("You:" if language == "English" else "ನೀವು:")

    if st.button("Send"):
        if user_message.strip():
            # Store user message
            st.session_state.chat_history.append({"role": "user", "text": user_message})

            # Analyze emotion of this turn
            _, _, scores, _ = analyze_text(user_message, language)
            st.session_state.chat_scores.append(scores)

            # Simple empathetic bot reply
            bot_reply = f"I hear you. It seems like you're feeling {max(scores, key=scores.get)}. Want to share more?"
            st.session_state.chat_history.append({"role": "bot", "text": bot_reply})

    # Display chat
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"🧑 **You:** {msg['text']}")
        else:
            st.markdown(f"🤖 **Mentor:** {msg['text']}")

    # End Analysis
    if st.button("✨ Analyze My Emotions"):
        if st.session_state.chat_scores:
            summary, avg_scores = generate_summary(
                [m["text"] for m in st.session_state.chat_history if m["role"] == "user"],
                st.session_state.chat_scores,
                language
            )
            st.markdown("### 📝 Conversation Summary")
            st.write(summary)

            # Trend Line
            df = pd.DataFrame(st.session_state.chat_scores)
            st.line_chart(df)

            # Save summary
            st.session_state.summaries.append({"mode": "Chat", "summary": summary, "scores": avg_scores})

# ------------------------
# SUMMARY ANALYSIS PAGE
# ------------------------
elif page == "Summary Analysis 📖":
    st.title("📖 My Summary Analysis")

    if not st.session_state.summaries:
        st.info("No summaries yet. Try Journal or Chat Mode first!")
    else:
        for i, entry in enumerate(st.session_state.summaries, 1):
            st.markdown(f"### {i}. {entry['mode']} Summary")
            st.write(entry["summary"])
            st.bar_chart(pd.DataFrame(entry["scores"].values(), index=entry["scores"].keys(), columns=["Score"]))


