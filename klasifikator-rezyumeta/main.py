import csv
import math
import re
from collections import Counter

try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    USE_SKLEARN = True
except ImportError:
    USE_SKLEARN = False


BG_STOP_WORDS = {
    "и", "в", "на", "с", "със", "по", "за", "от", "до", "се", "са", "е", "да",
    "че", "като", "при", "над", "под", "към", "или", "но", "а", "така", "също",
    "опит", "работа", "знания", "областта", "изготвяне", "управление"
}


def preprocess_text(text: str) -> str:
    """Почиства текста: малки букви, премахване на пунктуация и стоп-думи."""
    text = text.lower()
    text = re.sub(r"[^а-яa-z0-9\s\-]", " ", text)
    tokens = [word for word in text.split() if word not in BG_STOP_WORDS and len(word) > 1]
    return " ".join(tokens)


def classify_match(score: float) -> str:
    """Класифицира кандидата в категория според степента на сходство."""
    if score >= 0.30:
        return "Високо съответствие (Подходящ)"
    elif score >= 0.12:
        return "Средно съответствие (За разглеждане)"
    else:
        return "Ниско съответствие (Неподходящ)"


def run_with_sklearn(job_requirements: str, csv_path: str):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["clean_text"] = df["tekst"].apply(preprocess_text)
    clean_req = preprocess_text(job_requirements)

    corpus = [clean_req] + df["clean_text"].tolist()

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[а-яa-z0-9][а-яa-z0-9\-]*[а-яa-z0-9]\b"
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)

    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    df["shodstvo"] = similarities
    df["kategoriq"] = df["shodstvo"].apply(classify_match)
    df_sorted = df.sort_values(by="shodstvo", ascending=False)

    print("=" * 80)
    print("КЛАСИФИКАТОР НА РЕЗЮМЕТА ЧРЕЗ TF-IDF И КОСИНУСОВО СХОДСТВО")
    print("=" * 80)
    print(f"Ключови компетенции за позицията:\n{job_requirements}\n")
    print("-" * 80)
    print(f"{'№':<4} {'Кандидат':<22} {'Сходство':<12} {'Класификация'}")
    print("-" * 80)

    for idx, row in enumerate(df_sorted.itertuples(), start=1):
        print(f"{idx:<4} {row.kandidat:<22} {row.shodstvo:.4f}       {row.kategoriq}")

    print("-" * 80)

    feature_names = vectorizer.get_feature_names_out()
    top_candidate_idx = df_sorted.index[0] + 1
    req_vec = tfidf_matrix[0].toarray().flatten()
    cand_vec = tfidf_matrix[top_candidate_idx].toarray().flatten()
    shared_scores = req_vec * cand_vec
    top_terms_idx = shared_scores.argsort()[::-1][:5]
    matched_terms = [feature_names[i] for i in top_terms_idx if shared_scores[i] > 0]

    print(f"Топ кандидат: {df_sorted.iloc[0]['kandidat']}")
    print(f"Ключови съвпадащи компетенции (TF-IDF): {', '.join(matched_terms)}")
    print("=" * 80)


def run_fallback_pure_python(job_requirements: str, csv_path: str):
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    docs = [preprocess_text(job_requirements).split()] + [
        preprocess_text(r["tekst"]).split() for r in rows
    ]
    n_docs = len(docs)
    df_counts = Counter()
    for doc in docs:
        for term in set(doc):
            df_counts[term] += 1

    def tfidf_vec(tokens):
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        return {
            t: (count / total) * (math.log((n_docs + 1) / (df_counts[t] + 1)) + 1)
            for t, count in tf.items()
        }

    vectors = [tfidf_vec(d) for d in docs]
    req_v = vectors[0]

    def cos_sim(v1, v2):
        common = set(v1.keys()) & set(v2.keys())
        num = sum(v1[k] * v2[k] for k in common)
        den1 = math.sqrt(sum(val ** 2 for val in v1.values()))
        den2 = math.sqrt(sum(val ** 2 for val in v2.values()))
        return num / (den1 * den2) if den1 and den2 else 0.0

    results = []
    for i, r in enumerate(rows):
        score = cos_sim(req_v, vectors[i + 1])
        results.append((r["kandidat"], score, classify_match(score)))

    results.sort(key=lambda x: x[1], reverse=True)
    for idx, (name, score, cat) in enumerate(results, 1):
        print(f"{idx}. {name} | Сходство: {score:.4f} | {cat}")


if __name__ == "__main__":
    target_competencies = (
        "Python машинно обучение обработка на естествен език NLP "
        "scikit-learn pandas numpy TF-IDF анализ на данни алгоритми за класификация Git"
    )

    if USE_SKLEARN:
        run_with_sklearn(target_competencies, "data.csv")
    else:
        run_fallback_pure_python(target_competencies, "data.csv")