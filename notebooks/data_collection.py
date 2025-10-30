import yaml
with open("../config/config.yaml", "r") as f:  
    config = yaml.safe_load(f)  # Converts YAML text into a Python dictionary
# Extract data
API_KEY = config["api_key"]
CHANNEL_IDS = config["channel_ids"]

from googleapiclient.discovery import build
from datetime import datetime, timedelta, timezone
from dateutil.relativedelta import relativedelta
import pandas as pd
from tqdm import tqdm

try:
    import isodate
except ModuleNotFoundError:
    raise SystemExit(
        "Missing dependency 'isodate'. Install it with:\n"
        "C:\\Users\\LENOVO\\AppData\\Local\\Programs\\Python\\Python313\\python.exe -m pip install isodate"
    )

# YouTube API client
youtube = build("youtube", "v3", developerKey=API_KEY)

# A small seed list (replace/add your own channel IDs)
CHANNEL_IDS = [
    "UCYO_jab_esuFRV4b17AJtAw",  # 3Blue1Brown
    "UC8butISFwT-Wl7EV0hUK0BQ"  # freeCodeCamp
]

# ---------- HELPER FUNCTIONS ----------
def get_channel_stats(cid):
    """Fetch basic stats for a channel."""
    res = youtube.channels().list(
        part="snippet,statistics,contentDetails",
        id=cid
    ).execute()
    if not res["items"]:
        return None
    it = res["items"][0]
    stats = it["statistics"]
    snip = it["snippet"]
    playlist_id = it["contentDetails"]["relatedPlaylists"]["uploads"]
    return {
        "channel_id": cid,
        "channel_title": snip["title"],
        "channel_created": snip["publishedAt"],
        "subs": int(stats.get("subscriberCount", 0)),
        "views": int(stats.get("viewCount", 0)),
        "videos": int(stats.get("videoCount", 0)),
        "uploads_playlist": playlist_id
    }

def list_videos_in_playlist(playlist_id, published_after):
    """List all videos uploaded after a given date."""
    videos = []
    req = youtube.playlistItems().list(
        part="contentDetails,snippet",
        playlistId=playlist_id,
        maxResults=50
    )
    while req:
        res = req.execute()
        for it in res["items"]:
            pub = datetime.fromisoformat(
                it["snippet"]["publishedAt"].replace("Z", "+00:00")
            )
            if pub > published_after:
                videos.append(it["contentDetails"]["videoId"])
        req = youtube.playlistItems().list_next(req, res)
    return videos

def get_videos_stats(video_ids):
    """Fetch statistics for up to 50 videos at once."""
    stats_list = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i+50]
        res = youtube.videos().list(
            part="statistics,contentDetails,snippet",
            id=",".join(batch)
        ).execute()
        for v in res["items"]:
            s = v["statistics"]
            cd = v["contentDetails"]
            sn = v["snippet"]
            stats_list.append({
                "video_id": v["id"],
                "views": int(s.get("viewCount", 0)),
                "likes": int(s.get("likeCount", 0)),
                "comments": int(s.get("commentCount", 0)),
                "duration": cd.get("duration"),
                "publishedAt": sn.get("publishedAt")
            })
    return stats_list

def iso_to_sec(duration):
    """Convert ISO8601 duration (e.g. PT5M32S) → seconds."""
    try:
        return isodate.parse_duration(duration).total_seconds()
    except Exception:
        return None

# ---------- DATA COLLECTION ----------
print("Collecting data for last 3 months...")

end_date = datetime.now(timezone.utc)
start_date = end_date - relativedelta(months=3)

records = []

for cid in tqdm(CHANNEL_IDS):
    ch = get_channel_stats(cid)
    if not ch:
        continue

    vids = list_videos_in_playlist(ch["uploads_playlist"], published_after=start_date)
    if not vids:
        continue

    vstats = get_videos_stats(vids)
    dfv = pd.DataFrame(vstats)
    dfv["duration_sec"] = dfv["duration"].apply(iso_to_sec)

    # aggregate stats
    record = {
        "channel_id": cid,
        "channel_title": ch["channel_title"],
        "month_start": start_date.strftime("%Y-%m-%d"),
        "month_end": end_date.strftime("%Y-%m-%d"),
        "videos_uploaded": len(dfv),
        "avg_views_per_video": dfv["views"].mean(),
        "avg_likes_per_video": dfv["likes"].mean(),
        "avg_comments_per_video": dfv["comments"].mean(),
        "avg_video_length_sec": dfv["duration_sec"].mean(),
        "total_views_now": ch["views"],
        "subscribers_now": ch["subs"],
        "total_videos_now": ch["videos"],
        "channel_age_days": (datetime.now(timezone.utc) - 
                             datetime.fromisoformat(ch["channel_created"].replace("Z", "+00:00"))).days
    }
    records.append(record)

df = pd.DataFrame(records)

# ---------- CLEANUP & SAVE ----------
df.fillna(0, inplace=True)
df.to_csv("channel_months.csv", index=False)
print("✅ channel_months.csv saved! Rows:", len(df))
df.head()
