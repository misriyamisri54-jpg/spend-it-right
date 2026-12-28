"""Turns a video's title and tags into one topic and one format, using plain keyword lists."""
import re

TOPICS = {
    "suncare": ["sunscreen", "spf", "sun protection", "sunblock", "tanning", "sunburn"],
    "skincare": ["skincare", "skin care", "acne", "moisturizer", "serum", "face mask", "cleanser", "glowing skin"],
    "makeup": ["makeup", "make up", "lipstick", "foundation", "eyeshadow", "mascara", "eyeliner", "concealer"],
    "hair": ["hair", "hairstyle", "braid", "curls", "shampoo", "wig"],
    "nails": ["nail", "nails", "manicure"],
    "fashion": ["outfit", "fashion", "lookbook", "clothing", "style", "thrift"],
    "wellness": ["workout", "fitness", "yoga", "self care", "weight loss", "healthy"],
    "student life": ["college", "back to school", "student", "dorm", "campus", "university"],
    "home and diy": ["diy", "craft", "decor", "sewing", "knitting", "organize", "cleaning"],
    "food": ["recipe", "cooking", "baking", "meal"],
}
FORMATS = {
    "tutorial": ["tutorial", "how to", "step by step", "tips", "hacks", "beginner"],
    "review": ["review", "first impression", "tested", "worth it", " vs "],
    "routine": ["routine", "get ready with me", "grwm", "morning", "night time"],
    "haul": ["haul", "unboxing", "favorites", "favourites", "empties"],
    "vlog": ["vlog", "day in", "week in"],
}


def _compile(groups):
    return {k: re.compile("|".join(r"(?<!\w)" + re.escape(w.strip()) + r"(?!\w)" for w in ws)) for k, ws in groups.items()}


_T, _F = _compile(TOPICS), _compile(FORMATS)


def _best(text, title, table):
    """Most keyword hits wins; a hit in the title counts three times."""
    scores = {k: len(rx.findall(text)) + 3 * len(rx.findall(title)) for k, rx in table.items()}
    top = max(scores, key=scores.get)
    return top if scores[top] else "other"


def label(title, tags=""):
    title, tags = (title or "").lower(), (tags or "").lower()
    return _best(tags, title, _T), _best(tags, title, _F)
