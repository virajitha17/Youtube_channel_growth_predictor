import yaml
import joblib
import pandas as pd
from googleapiclient.discovery import build

model_path = "../results/models/random_forest_model.pkl"
scaler_path = "../results/models/scaler.pkl"

rf_model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

print("✅ Model and Scaler Loaded Successfully!")

# 🔹 Load YouTube API key from config file
with open("../config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

API_KEY = config["api_key"]  # Match the key name from config.yaml
youtube = build("youtube", "v3", developerKey=API_KEY)

print("✅ YouTube API client connected.")


def get_channel_stats(channel_id):
    """Fetch basic channel info: subscribers, views, and uploads playlist."""
    request = youtube.channels().list(
        part="snippet,statistics,contentDetails",
        id=channel_id
    )
    response = request.execute()

    if not response["items"]:
        raise ValueError(f"Channel {channel_id} not found or not accessible.")

    stats = response["items"][0]["statistics"]
    snippet = response["items"][0]["snippet"]

    return {
        "channel_title": snippet["title"],
        "subscribers_now": int(stats.get("subscriberCount", 0)),
        "views_total": int(stats.get("viewCount", 0)),
        "video_count": int(stats.get("videoCount", 0)),
        "uploads_playlist_id": response["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    }

def get_recent_video_metrics(uploads_playlist_id, max_results=10):
    """Fetch average views, likes, and comments from the most recent videos."""
    videos_req = youtube.playlistItems().list(
        part="contentDetails",
        playlistId=uploads_playlist_id,
        maxResults=max_results
    )
    videos_resp = videos_req.execute()
    video_ids = [v["contentDetails"]["videoId"] for v in videos_resp["items"]]

    views, likes, comments = [], [], []
    for vid in video_ids:
        video_stats = youtube.videos().list(
            part="statistics",
            id=vid
        ).execute()
        
        if video_stats["items"]:
            stats = video_stats["items"][0]["statistics"]
            views.append(int(stats.get("viewCount", 0)))
            likes.append(int(stats.get("likeCount", 0)))
            comments.append(int(stats.get("commentCount", 0)))

    # Calculate averages, handle empty lists
    avg_views = sum(views) / len(views) if views else 0
    avg_likes = sum(likes) / len(likes) if likes else 0
    avg_comments = sum(comments) / len(comments) if comments else 0

    return avg_views, avg_likes, avg_comments

def predict_live_channel(channel_id):
    """Fetch live channel data and predict next month's subscribers."""
    ch = get_channel_stats(channel_id)
    avg_views, avg_likes, avg_comments = get_recent_video_metrics(ch["uploads_playlist_id"])

    engagement_rate = (avg_likes + avg_comments) / avg_views if avg_views > 0 else 0
    views_per_subscriber = avg_views / (ch["subscribers_now"] + 1)

    # Prepare features
    X_new = pd.DataFrame([{
        "avg_views_per_video": avg_views,
        "avg_likes_per_video": avg_likes,
        "avg_comments_per_video": avg_comments,
        "engagement_rate": engagement_rate,
        "views_per_subscriber": views_per_subscriber
    }])

    # Scale features and predict
    X_new_scaled = scaler.transform(X_new)
    pred_subscribers = rf_model.predict(X_new_scaled)[0]

    return {
        "channel_title": ch["channel_title"],
        "current_subscribers": ch["subscribers_now"],
        "predicted_subscribers": int(pred_subscribers),
        "predicted_growth": int(pred_subscribers - ch["subscribers_now"])
    }

if __name__ == "__main__":
    # Interactive prediction
    channel_id = input("Enter YouTube channel ID: ")
    try:
        result = predict_live_channel(channel_id)
        print("\n📊 Prediction Results:")
        print(f"Channel: {result['channel_title']}")
        print(f"Current Subscribers: {result['current_subscribers']:,}")
        print(f"Predicted Next Month: {result['predicted_subscribers']:,}")
        print(f"Predicted Growth: {result['predicted_growth']:+,}")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
