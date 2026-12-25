# Privacy Policy

_Last updated: 2026-12-25_

**shorts-bot** is a personal automation project that generates a short educational video each day and uploads it to the owner's own YouTube channel using the YouTube Data API.

**What the app accesses.** It requests only the `youtube.upload` permission, and only for the YouTube account of the person who runs it (the developer). It uploads videos to that channel. It does not read, list, edit or delete any other YouTube data.

**What data is collected or stored.** The app does not collect, store, sell or share any personal data from users. Authorization credentials (OAuth client ID, client secret and refresh token) are kept only as encrypted GitHub Actions secrets in the developer's private repository settings and are used solely to upload the video. The only data written to the repository is a list of previously posted topics (`data/history.json`).

**Third parties.** Video scripts and images are generated with third-party services (Google Gemini and Pollinations) using only public trivia topics. No personal information is sent to them.

**Google API Services.** The app's use of information received from Google APIs adheres to the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including the Limited Use requirements.

**Revoking access.** Access can be revoked at any time at https://myaccount.google.com/permissions.

**Contact.** procoder858@gmail.com
