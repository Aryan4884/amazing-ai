"""One-time helper: run LOCALLY to obtain a YouTube refresh token.

Usage:
    pip install google-auth-oauthlib
    python scripts/get_youtube_token.py path/to/client_secret.json

A browser window opens; sign in with the Google account that owns the YouTube channel
and approve. Copy the three printed values into GitHub repo secrets.
"""
import json
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "client_secret.json"
    flow = InstalledAppFlow.from_client_secrets_file(path, SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token:
        sys.exit("No refresh token returned. Revoke the app's access in your Google account and retry.")
    print("\nAdd these as GitHub repository secrets:\n")
    print(f"YT_CLIENT_ID     = {creds.client_id}")
    print(f"YT_CLIENT_SECRET = {creds.client_secret}")
    print(f"YT_REFRESH_TOKEN = {creds.refresh_token}")


if __name__ == "__main__":
    main()
