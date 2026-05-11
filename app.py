from flask import Flask, render_template, request, jsonify
from groq import Groq
from newsapi import NewsApiClient
import feedparser
import requests
import os
import re
import json
import markdown
import time
from datetime import datetime
from urllib.parse import quote_plus
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)

# ── API Clients ──────────────────────────────────────────────────────────────
groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
newsapi = NewsApiClient(api_key=os.getenv('NEWS_API_KEY'))

GROQ_MODEL_HEAVY = 'llama-3.3-70b-versatile'  # Single model for all features
GROQ_MODEL_FAST  = 'llama-3.3-70b-versatile'  # Same — 70B everywhere

# Google News RSS topic IDs for trending news
GNEWS_TOPICS = {
    'Technology': 'CAAqJggKIiBDQkFTRWdvSUwyMHZNRGRqTVhZU0FtVnVHZ0pWVXlnQVAB',
    'Business':   'CAAqJggKIiBDQkFTRWdvSUwyMHZNRGRuTjFJU0FtVnVHZ0pWVXlnQVAB',
    'Sports':     'CAAqJggKIiBDQkFTRWdvSUwyMHZNRFp1ZEdvU0FtVnVHZ0pWVXlnQVAB',
    'Health':     'CAAqIQgKIhtDQkFTRGdvSUwyMHZNR3QwTlRFU0FtVnVLQUFQAQ',
    'Science':    'CAAqJggKIiBDQkFTRWdvSUwyMHZNRFp0Y1RFU0FtVnVHZ0pWVXlnQVAB',
    'Entertainment': 'CAAqJggKIiBDQkFTRWdvSUwyMHZNREpxYW5RU0FtVnVHZ0pWVXlnQVAB',
}

REGION_GNEWS = {
    'India': 'IN', 'US': 'US', 'UK': 'GB', 'Australia': 'AU',
    'Canada': 'CA', 'Germany': 'DE', 'France': 'FR', 'Japan': 'JP',
    'China': 'CN', 'Brazil': 'BR', 'Worldwide': 'US'
}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def gnews_search(query: str, max_results: int = 8):
    """Search Google News RSS; returns (text, sources_list)."""
    try:
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(url)
        entries = feed.entries[:max_results]
        if not entries:
            return "No search results found.", []
        snippets, sources = [], []
        for e in entries:
            title   = e.get('title', '')
            link    = e.get('link', '')
            summary = re.sub(r'<[^>]+>', '', e.get('summary', ''))[:150]
            pub     = e.get('published', '')
            src     = e.get('source', {}).get('title', 'Unknown')
            snippets.append(f"• **{title}**\n  Source: {src} | {pub}\n  {summary}\n  URL: {link}")
            sources.append({'title': title, 'url': link, 'source': src})
        return "\n\n".join(snippets), sources
    except Exception as exc:
        return f"News search error: {exc}", []


def gnews_topic_feed(topic_id: str, region_code: str = 'US', max_results: int = 10) -> list:
    """Fetch articles from a Google News topic RSS feed."""
    try:
        url = f"https://news.google.com/rss/topics/{topic_id}?hl=en-{region_code}&gl={region_code}&ceid={region_code}:en"
        feed = feedparser.parse(url)
        items = []
        for e in feed.entries[:max_results]:
            title = e.get('title', '')
            if not title or '[Removed]' in title:
                continue
            summary = re.sub(r'<[^>]+>', '', e.get('summary', ''))[:250]
            items.append({
                "title": title,
                "summary": summary or "Click to read the full article.",
                "source": e.get('source', {}).get('title', 'Google News'),
                "url": e.get('link', '#'),
                "publishedAt": e.get('published', ''),
                "importance": "High"
            })
        return items
    except Exception:
        return []


def gnews_general_feed(region_code: str = 'US', max_results: int = 10) -> list:
    """Fetch top headlines from Google News general RSS."""
    try:
        url = f"https://news.google.com/rss?hl=en-{region_code}&gl={region_code}&ceid={region_code}:en"
        feed = feedparser.parse(url)
        items = []
        for e in feed.entries[:max_results]:
            title = e.get('title', '')
            if not title or '[Removed]' in title:
                continue
            summary = re.sub(r'<[^>]+>', '', e.get('summary', ''))[:250]
            items.append({
                "title": title,
                "summary": summary or "Click to read the full article.",
                "source": e.get('source', {}).get('title', 'Google News'),
                "url": e.get('link', '#'),
                "publishedAt": e.get('published', ''),
                "importance": "High"
            })
        return items
    except Exception:
        return []


def groq_chat(system: str, user: str, max_tokens: int = 1500, model: str = None) -> str:
    """Call Groq LLM with exponential backoff on rate limits."""
    use_model = model or GROQ_MODEL_HEAVY
    for attempt in range(3):
        try:
            resp = groq_client.chat.completions.create(
                model=use_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                max_tokens=max_tokens,
                temperature=0.7,
            )
            return resp.choices[0].message.content
        except Exception as e:
            err = str(e)
            if '429' in err or 'rate_limit' in err.lower():
                if attempt < 2:
                    time.sleep((attempt + 1) * 10)
                    continue
                raise Exception("AI rate limit reached. Please wait a moment and try again.")
            raise e


# ── Page Routes ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generator')
def generator():
    return render_template('generator.html')

@app.route('/detector')
def detector():
    return render_template('detector.html')

@app.route('/checker')
def checker():
    return render_template('checker.html')

@app.route('/trending')
def trending():
    return render_template('trending.html')


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.route('/api/generate-article', methods=['POST'])
def generate_article():
    try:
        data = request.json or {}
        topic      = data.get('topic', '').strip()
        word_limit = data.get('word_limit', 500)
        nature     = data.get('nature', 'Formal')

        if not topic or len(topic) < 3:
            return jsonify({'success': False, 'error': 'Topic must be at least 3 characters.'}), 400
        if len(topic) > 500:
            return jsonify({'success': False, 'error': 'Topic too long (max 500 chars).'}), 400

        # Real-time Google News search — keep context small to stay within TPM limits
        search_ctx,  sources1 = gnews_search(f"{topic} latest news", max_results=3)
        search_ctx2, sources2 = gnews_search(f"{topic} update {datetime.now().year}", max_results=2)
        combined_ctx = search_ctx + "\n\n" + search_ctx2
        seen, unique_sources = set(), []
        for s in (sources1 + sources2):
            if s['url'] not in seen:
                seen.add(s['url'])
                unique_sources.append(s)

        today = datetime.now().strftime("%B %d, %Y")

        system = "You are an AP Style journalist. Write concise, factual news articles using only the provided context. Attribute every fact to its source."
        user = f"""Write an AP Style news article. Topic: {topic} | ~{word_limit} words | Tone: {nature} | Date: {today}

Structure: Headline (title case) → Dateline (CITY, {today} —) → Lead (Who/What/When/Where/Why, ≤35 words) → Body paragraphs (each fact attributed to source) → Conclusion.

NEWS CONTEXT:
{combined_ctx}

Write the complete article:"""

        raw        = groq_chat(system, user, max_tokens=900, model=GROQ_MODEL_HEAVY)
        article    = markdown.markdown(raw, extensions=['tables', 'fenced_code'])
        word_count = len(raw.split())
        return jsonify({
            'success': True, 'article': article,
            'raw_text': raw, 'word_count': word_count,
            'sources': unique_sources[:8]
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/detect-fake-news', methods=['POST'])
def detect_fake_news():
    try:
        data      = request.json or {}
        news_text = data.get('news_text', '').strip()

        if not news_text or len(news_text) < 20:
            return jsonify({'success': False, 'error': 'Please provide at least 20 characters.'}), 400
        if len(news_text) > 10000:
            return jsonify({'success': False, 'error': 'Text too long (max 10,000 chars).'}), 400

        # Strip HTML tags (in case user pasted rendered article)
        clean_text = re.sub(r'<[^>]+>', '', news_text).strip()

        # Step 2: Extract headline + first paragraph for focused search
        lines      = [l.strip() for l in clean_text.split('\n') if l.strip()]
        headline   = lines[0][:120] if lines else clean_text[:120]
        first_para = lines[1][:200] if len(lines) > 1 else ''

        # Step 3: Two targeted searches (kept small to stay within 70B TPM limits)
        search1, _ = gnews_search(headline, max_results=3)
        search2, _ = gnews_search(f"fact check {headline}", max_results=2)
        search3    = ""
        if first_para:
            search3, _ = gnews_search(f"{first_para[:100]} news", max_results=2)
        all_ctx = f"SEARCH 1 — Topic news:\n{search1}\n\nSEARCH 2 — Fact-check:\n{search2}\n\nSEARCH 3 — Claims:\n{search3}"

        system = "You are a fact-checker. Verify specific claims in the article against live news. AI-written or paraphrased articles are NOT automatically fake. Only rate 'Inaccurate' if claims are directly contradicted by search results."
        user = f"""Fact-check this article against the search results below.

ARTICLE:
{clean_text[:800]}

SEARCH RESULTS:
{all_ctx[:1200]}

Provide:
**VERDICT:** Accurate / Mostly Accurate / Partially Accurate / Inaccurate / Unverifiable (with confidence %, e.g. "Mostly Accurate — 82% confidence")
**CLAIM VERIFICATION:** 3 key claims — ✅ Verified | ⚠️ Partial | ❌ Contradicted | ❓ Unverifiable
**SOURCING QUALITY:** 1 sentence
**RED FLAGS:** Genuine issues only
**OVERALL ASSESSMENT:** 2 sentences"""

        raw        = groq_chat(system, user, max_tokens=700, model=GROQ_MODEL_FAST)
        analysis   = markdown.markdown(raw, extensions=['tables', 'fenced_code'])
        confidence = 50
        verdict    = 'Unverifiable'
        m = re.search(r'(\d+)%\s*confidence', raw, re.IGNORECASE)
        if m: confidence = int(m.group(1))
        v = re.search(r'\*\*VERDICT:\*\*\s*([^\n(—]+)', raw)
        if v: verdict = v.group(1).strip().rstrip('—').strip()
        return jsonify({
            'success': True, 'analysis': analysis,
            'confidence': confidence, 'verdict': verdict
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/check-format', methods=['POST'])
def check_format():
    try:
        data         = request.json or {}
        article_text = data.get('article_text', '').strip()

        if not article_text or len(article_text) < 20:
            return jsonify({'success': False, 'error': 'Please provide at least 20 characters.'}), 400
        if len(article_text) > 10000:
            return jsonify({'success': False, 'error': 'Text too long (max 10,000 chars).'}), 400

        clean_text = re.sub(r'<[^>]+>', '', article_text).strip()

        system = "You are a senior AP Style editor. Score fairly: 7-9 out of 10 for well-structured articles. Never penalise AI-written articles. Be direct and specific."
        user = f"""Review this news article for AP Style compliance. Article:
---
{clean_text[:1400]}
---
Write your review in this format:

SCORE: (overall score, a single number from 1 to 10)
PUBLISHABILITY: (one of: Ready to Publish, Needs Minor Edits, Needs Revision, Major Rewrite)

HEADLINE: (score out of 10) | (your comment on the headline quality)
DATELINE: (score out of 10) | (your comment on dateline presence and format)
LEAD: (score out of 10) | (your comment on whether lead answers who what when where why)
BODY: (score out of 10) | (your comment on inverted pyramid and paragraph structure)
ATTRIBUTION: (score out of 10) | (your comment on how well facts are attributed to sources)
CONCLUSION: (score out of 10) | (your comment on the closing paragraph)

STRENGTHS:
- (first specific strength of the article)
- (second specific strength)
- (third specific strength)

IMPROVEMENTS:
- (first specific actionable fix)
- (second specific actionable fix)
- (third specific actionable fix)

AP_CHECK:
Numbers: (PASS or FAIL)
Attribution: (PASS or FAIL)
Active voice: (PASS or FAIL)
Sentence length: (PASS or FAIL)
Headline style: (PASS or FAIL)"""

        raw      = groq_chat(system, user, max_tokens=600, model=GROQ_MODEL_FAST)
        feedback = markdown.markdown(raw, extensions=['tables', 'fenced_code'])
        score = None
        m = re.search(r'^SCORE:\s*(\d+)', raw, re.MULTILINE)
        if m: score = int(m.group(1))
        return jsonify({'success': True, 'feedback': feedback, 'raw': raw, 'score': score})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/trending-news', methods=['POST'])
def trending_news():
    try:
        data = request.json
        region   = data.get('region', 'Worldwide')
        category = data.get('category', 'All')

        region_code = REGION_GNEWS.get(region, 'US')
        news_items  = []

        # ── Try NewsAPI first ──────────────────────────────────────────────
        try:
            country_map = {
                'India': 'in', 'US': 'us', 'UK': 'gb', 'Australia': 'au',
                'Canada': 'ca', 'Germany': 'de', 'France': 'fr', 'Japan': 'jp',
                'China': 'cn', 'Brazil': 'br', 'Worldwide': 'us'
            }
            cat_map = {
                'Technology': 'technology', 'Sports': 'sports', 'Business': 'business',
                'Entertainment': 'entertainment', 'Health': 'health',
                'Science': 'science', 'All': 'general'
            }
            headlines = newsapi.get_top_headlines(
                country=country_map.get(region, 'us'),
                category=cat_map.get(category, 'general'),
                page_size=10
            )
            for a in (headlines.get('articles') or []):
                title = a.get('title') or ''
                if not title or '[Removed]' in title:
                    continue
                news_items.append({
                    "title": title,
                    "summary": a.get('description') or 'Click to read the full article.',
                    "category": category if category != 'All' else 'General',
                    "source": (a.get('source') or {}).get('name', 'Unknown'),
                    "importance": "High",
                    "url": a.get('url', '#'),
                    "publishedAt": a.get('publishedAt', '')
                })
        except Exception:
            pass  # Fall through to Google News RSS

        # ── Fallback / supplement with Google News RSS ─────────────────────
        if len(news_items) < 5:
            topic_id = GNEWS_TOPICS.get(category)
            if topic_id:
                rss_items = gnews_topic_feed(topic_id, region_code, max_results=10)
            else:
                rss_items = gnews_general_feed(region_code, max_results=10)

            # Add category field to RSS items
            for item in rss_items:
                item['category'] = category if category != 'All' else 'General'
            news_items.extend(rss_items)

        # ── Final fallback: keyword search on Google News ──────────────────
        if not news_items:
            query = f"{category} news {region} today" if category != 'All' else f"top news {region} today"
            url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(url)
            for e in feed.entries[:10]:
                title = e.get('title', '')
                if not title:
                    continue
                summary = re.sub(r'<[^>]+>', '', e.get('summary', ''))[:250]
                news_items.append({
                    "title": title,
                    "summary": summary or 'Click to read the full article.',
                    "category": category if category != 'All' else 'General',
                    "source": e.get('source', {}).get('title', 'Google News'),
                    "importance": "Medium",
                    "url": e.get('link', '#'),
                    "publishedAt": e.get('published', '')
                })

        return jsonify({'success': True, 'news': news_items[:10]})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)