"""YouTube Data API v3 upload using a long-lived OAuth refresh token."""
import logging
import os
import time
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from . import config

log = logging.getLogger(__name__)

TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
RETRIABLE_STATUS = {500, 502, 503, 504}


def get_service():
    missing = [
        k for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN") if not os.getenv(k)
    ]
    if missing:
        raise RuntimeError(f"Missing YouTube credentials: {', '.join(missing)}")
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri=TOKEN_URI,
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=SCOPES,
    )
    creds.refresh(Request())  # fails loudly here if the token was revoked/expired
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def build_metadata(draft: dict) -> tuple[str, str, list[str]]:
    title = draft["title"].strip()
    if len(title) <= 91 and "#shorts" not in title.lower():
        title = f"{title} #Shorts"
    title = title[:100]

    description = (
        f"{draft['description'].strip()}\n\n"
        "#Shorts #facts #didyouknow\n\n"
        "Script, images and voice are AI-generated."
    )

    tags, total = [], 0
    for tag in draft.get("tags", []):
        tag = tag.strip().lstrip("#")
        if tag and total + len(tag) + 1 <= 450:
            tags.append(tag)
            total += len(tag) + 1
    return title, description, tags


def _resumable_upload(request) -> dict:
    response, retries = None, 0
    while response is None:
        try:
            _, response = request.next_chunk()
        except HttpError as exc:
            if exc.resp.status in RETRIABLE_STATUS and retries < 5:
                retries += 1
                log.warning("Upload got HTTP %s, retry %d", exc.resp.status, retries)
                time.sleep(2 ** retries)
            else:
                raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            if retries >= 5:
                raise
            retries += 1
            log.warning("Upload connection error (%s), retry %d", exc, retries)
            time.sleep(2 ** retries)
    return response


def _insert(service, video_path: Path, body: dict) -> dict:
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)
    return _resumable_upload(request)


def upload(video_path: Path, draft: dict, privacy: str = "public") -> str:
    """Upload the video and return its YouTube video id."""
    service = get_service()
    title, description, tags = build_metadata(draft)
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": config.YT_CATEGORY_ID,
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    if config.YT_DISCLOSE_SYNTHETIC:
        body["status"]["containsSyntheticMedia"] = True

    try:
        result = _insert(service, video_path, body)
    except HttpError as exc:
        # If the API rejects the synthetic-media flag, retry without it rather than lose the day.
        if exc.resp.status == 400 and "containsSyntheticMedia" in str(exc):
            log.warning("API rejected containsSyntheticMedia; retrying without it")
            body["status"].pop("containsSyntheticMedia", None)
            result = _insert(service, video_path, body)
        else:
            raise
    video_id = result["id"]
    log.info("Uploaded https://youtube.com/shorts/%s (%s)", video_id, privacy)
    return video_id
