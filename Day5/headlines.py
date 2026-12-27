#!/usr/bin/env python3
"""Print the top 5 BBC News headlines."""
import sys
import requests
from bs4 import BeautifulSoup

URL = "https://www.bbc.com/news"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
WANTED = 5


def fetch(url):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
    except requests.RequestException as e:
        sys.exit(f"Request failed: {e}")
    if resp.status_code != 200:
        sys.exit(f"Unexpected status code: {resp.status_code}")
    return resp.text


def extract(html, limit=WANTED):
    soup = BeautifulSoup(html, "html.parser")
    # Preferred selector; fall back to any h2 if the site changes its attributes.
    tags = soup.select('h2[data-testid="card-headline"]') or soup.find_all("h2")
    seen, result = set(), []
    for tag in tags:
        text = " ".join(tag.get_text().split())  # strip + collapse whitespace
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        result.append(text)
        if len(result) == limit:
            break
    return result


def main():
    headlines = extract(fetch(URL))
    if not headlines:
        sys.exit("No headlines found. The selector may be outdated, or the page is JavaScript-rendered.")
    for i, h in enumerate(headlines, 1):
        print(f"{i}. {h}")
    if len(headlines) < WANTED:
        print(f"(Only {len(headlines)} headlines found.)")


if __name__ == "__main__":
    main()