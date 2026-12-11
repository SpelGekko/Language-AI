import re, string
import numpy as np

PUNCT = [",", ";", ":", "(", ")", '"', "'", "-", "—", "–", ".", "?", "!", "/", "%", "&", "[", "]"]
PH = ["[MATH]", "[CITE]", "[REF]", "[NUM]"]
FUNC = ["the", "of", "and", "a", "to", "in", "is", "we", "that", "for", "this", "with", "as", "by", "on", "are", "be", "which", "it", "an", "our", "can", "these", "from", "at", "not", "also", "while", "thus", "however", "such", "both", "here", "where", "its", "their", "has", "have", "was", "were", "been", "one", "two", "more", "than", "between", "each", "into", "but", "or", "so", "if", "i.e.", "e.g.", "et", "al."]

def style_features(text):
    words = text.split()
    nw = len(words)
    plain = [w.strip(string.punctuation) for w in words]
    plain = [w for w in plain if w]
    wl = np.array([len(w) for w in plain]) if plain else np.array([0])
    lower = text.lower()
    lw = [w.lower().strip(string.punctuation) for w in words]
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    f = {}
    for p in PH: f["ph_" + p] = text.count(p)
    f["ph_total"] = sum(f["ph_" + p] for p in PH)
    for p in PUNCT: f["p_" + p] = text.count(p)
    f["chars"] = len(text)
    f["wl_mean"] = wl.mean(); f["wl_std"] = wl.std(); f["wl_max"] = wl.max()
    f["frac_long8"] = (wl >= 8).mean(); f["frac_long12"] = (wl >= 12).mean(); f["frac_short3"] = (wl <= 3).mean()
    f["ttr"] = len(set(lw)) / max(1, nw)
    f["frac_cap"] = np.mean([w[:1].isupper() for w in words])
    f["frac_allcaps"] = np.mean([w.isupper() and len(w) > 1 and not w.startswith("[") for w in words])
    f["frac_digit"] = np.mean([any(c.isdigit() for c in w) for w in words])
    f["n_sent"] = len(sents)
    f["sent_len_mean"] = np.mean([len(s.split()) for s in sents])
    f["ends_period"] = float(text.rstrip().endswith("."))
    f["ends_comma"] = float(text.rstrip().endswith(","))
    f["starts_lower"] = float(text[:1].islower())
    f["starts_ph"] = float(text.startswith("["))
    f["nonascii"] = sum(ord(c) > 127 for c in text)
    f["hyphen_words"] = sum("-" in w and not w.startswith("[") for w in words)
    f["paren_words"] = len(re.findall(r"\([^)]*\)", text))
    f["ph_adjacent"] = len(re.findall(r"\]\s*\[", text))
    f["ph_glued"] = len(re.findall(r"\w\[|\]\w", text))
    f["double_space"] = text.count("  ")
    f["space_before_punct"] = len(re.findall(r" [,.;:]", text))
    for w in FUNC: f["fw_" + w] = lw.count(w)
    f["oxford_comma"] = len(re.findall(r", and |, or ", text))
    f["comma_per_sent"] = f["p_,"] / max(1, f["n_sent"])
    return f

def style_matrix(texts):
    rows = [style_features(t) for t in texts]
    names = list(rows[0].keys())
    return np.array([[r[n] for n in names] for r in rows], dtype=float), names
