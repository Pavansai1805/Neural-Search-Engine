"""
ingest.py
---------
Pulls fresh items from a set of RSS feeds. This is the "real-time"
data source: call fetch_new_items() on a schedule (see main.py) and
feed the results into NeuralSearchEngine.add_documents().

Swap FEEDS for any feeds relevant to you, or replace this whole
module with a different live source (an API poller, a folder
watcher, a Kafka consumer, etc.) — the rest of the system doesn't
care where documents come from, only that add_documents() gets
dicts with title/text/url/source.
"""

import feedparser

FEEDS = {
    "hacker_news": "https://hnrss.org/frontpage",
    "bbc_tech": "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "reuters_tech": "https://www.reutersagency.com/feed/?best-topics=tech",
}


def fetch_new_items() -> list[dict]:
    items = []
    for source, url in FEEDS.items():
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            print(f"[ingest] failed to fetch {source}: {e}")
            continue

        for entry in feed.entries:
            title = getattr(entry, "title", "").strip()
            summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
            link = getattr(entry, "link", "")
            if not title or not link:
                continue
            items.append(
                {
                    "title": title,
                    "text": summary[:2000],  # cap length
                    "url": link,
                    "source": source,
                }
            )
    return items
