import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yaml
import os
import matplotlib.pyplot as plt
from googleapiclient.discovery import build

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="YouTube Channel Growth Predictor",
    page_icon="🎬",
    layout="centered",
)

# --- TITLE ---
st.markdown("<h1 style='text-align: center;'>🎬 YouTube Channel Growth Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Paste a YouTube channel URL below to predict next month's subscriber growth and estimated total count using Machine Learning.</p>", unsafe_allow_html=True)

# --- LOAD MODEL & SCALER ---
model_path = "./results/models/random_forest_model.pkl"
scaler_path = "./results/models/scaler.pkl"
rf_model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# --- LOAD YOUTUBE API ---
try:
    with open("./config/config.yaml", "r") as f:
        config = yaml.safe_load(f) or {}
except FileNotFoundError:
    st.error("❌ Config file not found at ./config/config.yaml")
    st.stop()

# Try different possible key names and environment variable
API_KEY = (
    config.get("YOUTUBE_API_KEY") or 
    config.get("youtube_api_key") or 
    config.get("api_key") or 
    os.getenv("YOUTUBE_API_KEY")
)

if not API_KEY:
    st.error("""
    ❌ YouTube API key not found! Either:
    1. Add 'YOUTUBE_API_KEY: your-key' to config/config.yaml
    2. Add 'api_key: your-key' to config/config.yaml
    3. Set YOUTUBE_API_KEY environment variable
    """)
    st.stop()

youtube = build("youtube", "v3", developerKey=API_KEY)

# --- HELPER FUNCTIONS ---
def extract_channel_id(url: str):
    """Extract channel ID from YouTube channel URL."""
    if "channel/" in url:
        return url.split("channel/")[1].split("/")[0]
    elif "user/" in url or "@" in url:
        # Optional enhancement for username-based URLs (future use)
        return None
    else:
        return None

def get_channel_stats(channel_id):
    request = youtube.channels().list(part="snippet,statistics,contentDetails", id=channel_id)
    response = request.execute()
    if not response["items"]:
        raise ValueError("⚠️ Channel not found!")
    stats = response["items"][0]["statistics"]
    snippet = response["items"][0]["snippet"]
    return {
        "channel_title": snippet["title"],
        "subscribers_now": int(stats.get("subscriberCount", 0)),
        "views_total": int(stats.get("viewCount", 0)),
        "video_count": int(stats.get("videoCount", 0)),
    }

def get_recent_video_metrics(channel_id, max_results=10):
    playlist_req = youtube.channels().list(part="contentDetails", id=channel_id)
    playlist_resp = playlist_req.execute()
    uploads_playlist_id = playlist_resp["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]

    videos_req = youtube.playlistItems().list(part="contentDetails", playlistId=uploads_playlist_id, maxResults=max_results)
    videos_resp = videos_req.execute()
    video_ids = [v["contentDetails"]["videoId"] for v in videos_resp["items"]]

    views, likes, comments = [], [], []
    for vid in video_ids:
        stats_req = youtube.videos().list(part="statistics", id=vid)
        stats_resp = stats_req.execute()
        stt = stats_resp["items"][0]["statistics"]
        views.append(int(stt.get("viewCount", 0)))
        likes.append(int(stt.get("likeCount", 0)))
        comments.append(int(stt.get("commentCount", 0)))

    return np.mean(views), np.mean(likes), np.mean(comments)

def predict_live_channel(channel_id):
    ch = get_channel_stats(channel_id)
    avg_views, avg_likes, avg_comments = get_recent_video_metrics(channel_id)

    engagement_rate = (avg_likes + avg_comments) / avg_views if avg_views > 0 else 0
    views_per_subscriber = avg_views / (ch["subscribers_now"] + 1)

    X_new = pd.DataFrame([{
        "avg_views_per_video": avg_views,
        "avg_likes_per_video": avg_likes,
        "avg_comments_per_video": avg_comments,
        "engagement_rate": engagement_rate,
        "views_per_subscriber": views_per_subscriber
    }])

    X_scaled = scaler.transform(X_new)
    predicted_growth = rf_model.predict(X_scaled)[0]
    total_next_month = ch["subscribers_now"] + predicted_growth

    return ch["channel_title"], ch["subscribers_now"], predicted_growth, total_next_month

# --- STREAMLIT UI ---
st.markdown("### Enter YouTube Channel URL:")
channel_url = st.text_input("Paste YouTube Channel URL",placeholder="https://www.youtube.com/channel/CHANNEL_ID")

if st.button("🔍 Predict"):
    with st.spinner("Fetching channel data and making prediction..."):
        try:
            channel_id = extract_channel_id(channel_url)
            if not channel_id:
                st.error("❌ Invalid URL format. Please paste a valid channel URL (containing /channel/).")
            else:
                title, current_subs, predicted_growth, total_next_month = predict_live_channel(channel_id)
                st.success(f"✅ Prediction completed for **{title}**")

                col1, col2 = st.columns(2)
                col1.metric("👥 Current Subscribers", f"{current_subs:,}")
                col2.metric("📈 Predicted Subscriber Growth (Next Month)", f"{int(predicted_growth):,}")

                st.markdown("---")
                st.metric("🌟 Estimated Total Subscribers After One Month", f"{int(total_next_month):,}")
        except Exception as e:
            st.error(f"❌ Error: {e}")
        
        st.divider()
        st.subheader("📉 Predicted Growth Chart")

        fig, ax = plt.subplots()
        current = current_subs
        predicted = total_next_month
        ax.bar(["Current", "Predicted"], [current, predicted], color=["skyblue", "lightgreen"])
        ax.set_ylabel("Subscribers")
        ax.set_title(f"Subscriber Growth for {title}")
        st.pyplot(fig)
