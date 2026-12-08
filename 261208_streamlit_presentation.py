"""
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HEADERS = {"User-Agent": "ConTinder/1.0 (your_email@example.com)"}


@st.cache_data(show_spinner=False, ttl=3600)
def get_wiki_text(title):
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query", "prop": "extracts", "explaintext": 1,
            "titles": title, "format": "json", "redirects": 1,
        },
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    return page.get("extract", "")  # missing pages have no "extract"


st.title("ConTinder: See if it matches")
st.header("Tinder, but for your taste in *any* content in the world")
st.caption("No need to let algorithm learn you; no need to watch or listen or read anything beforehand; introducing a simple indicator if your pick will worth your time!")
st.subheader("Type in titles or names as in Wikipedia title format for higher accuracy.")
st.caption("If error occurred, make sure you type in the full correct title with proper capitalization and specify literary type in parentheses.")
st.divider()

query1 = st.text_input("Which film/tv series/artist/novel/etc. describes you the most?", placeholder="e.g. Call Me by Your Name (film)")
query2 = st.text_input("See if it matches", placeholder="e.g. La La Land")
query3 = st.text_input("and", placeholder="e.g. NewJeans")

queries = [q.strip() for q in (query1, query2, query3)]

# Guard 1: wait until everything is filled in
if not all(queries):
    st.info("Fill in all three titles to see your match.")
    st.stop()

# Guard 2: duplicates would break label-based lookups
if len({q.lower() for q in queries}) < 3:
    st.warning("Please enter three different titles.")
    st.stop()

# Guard 3: make sure each page actually exists
texts = []
for q in queries:
    try:
        t = get_wiki_text(q)
    except requests.RequestException:
        st.error("Couldn't reach Wikipedia. Please try again in a moment.")
        st.stop()
    if not t.strip():
        st.error(f'No Wikipedia article found for "{q}". Check the spelling, capitalization, or add a qualifier like "(film)".')
        st.stop()
    texts.append(t)

# Similarity (positional, so labels can never clash)
tfidf = TfidfVectorizer().fit_transform(texts)
sim = cosine_similarity(tfidf)
s2, s3 = sim[0, 1], sim[0, 2]

st.divider()

st.metric("You will like " + queries[1] + " at", f"{s2 * 100:.1f}%", f"{(s2 - s3) * 100:.1f}%")
st.metric("You won't regret choosing " + queries[2] + " at", f"{s3 * 100:.1f}%", f"{(s3 - s2) * 100:.1f}%")

if s2 >= 0.6 and s3 >= 0.6:
    st.write("Both are your matches: " + queries[1] + " & " + queries[2] + "! Up to you then.")
elif s2 >= 0.6:
    st.write(queries[1] + ", it's a match!")
elif s3 >= 0.6:
    st.write(queries[2] + ", it's a match!")
else:
    st.write("You know, these are not the only ones the entertainment industry has prepared for you. Try another one.")

st.divider()
st.caption("created by Minseung Sagong as a part of personal project portfolio")
