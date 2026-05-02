import pandas as pd
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

INPUT_PATH = "../support_tickets/support_tickets.csv"
OUTPUT_PATH = "../output.csv"
LOG_PATH = "../log.txt"


# -------------------------------
# CLEAN TEXT
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text


# -------------------------------
# CLEAN RESPONSE
# -------------------------------
def clean_response(text):
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if (
            line.startswith("#") or
            line.startswith("---") or
            "title:" in line or
            "slug:" in line or
            "source_url" in line or
            "last_updated" in line or
            line.startswith(">") or
            "**" in line
        ):
            continue

        cleaned.append(line)

    return " ".join(cleaned[:2])


# -------------------------------
# CLASSIFICATION
# -------------------------------
def classify_request(text):
    if any(x in text for x in ["error", "not working", "fail", "bug", "down"]):
        return "bug"

    if any(x in text for x in ["feature", "add", "improve", "suggest"]):
        return "feature_request"

    return "product_issue"


# -------------------------------
# PRODUCT AREA
# -------------------------------
def detect_product_area(text):
    if any(x in text for x in ["payment", "card", "transaction", "charged", "refund"]):
        return "payments"

    if any(x in text for x in ["login", "account", "password", "access", "workspace"]):
        return "authentication"

    if any(x in text for x in ["test", "assessment", "submission", "interview", "score"]):
        return "assessments"

    if any(x in text for x in ["api", "integration", "bedrock"]):
        return "api"

    if any(x in text for x in ["fraud", "security", "vulnerability"]):
        return "security"

    return "general"


# -------------------------------
# RISK DETECTION
# -------------------------------
def assess_risk(text):
    critical = [
        "fraud", "unauthorized", "scam", "stolen",
        "identity theft", "security vulnerability"
    ]

    high = [
        "charged", "refund", "payment failed",
        "hacked", "locked", "money"
    ]

    if any(x in text for x in critical):
        return "critical"

    if any(x in text for x in high):
        return "high"

    return "low"


# -------------------------------
# LOAD DOCS
# -------------------------------
def load_docs():
    docs = []
    base_path = "../data"

    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith(".txt") or file.endswith(".md"):
                try:
                    with open(os.path.join(root, file), "r", encoding="utf-8") as f:
                        content = f.read()
                        chunks = content.split("\n\n")

                        for chunk in chunks:
                            chunk = chunk.strip()
                            if len(chunk) > 50:
                                docs.append(chunk)
                except:
                    pass

    return docs


# -------------------------------
# TF-IDF
# -------------------------------
def build_vectorizer(docs):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.95,
        min_df=1
    )
    doc_vectors = vectorizer.fit_transform(docs)
    return vectorizer, doc_vectors


# -------------------------------
# RETRIEVAL
# -------------------------------
def retrieve(text, docs, vectorizer, doc_vectors):
    query_vec = vectorizer.transform([text])
    similarities = cosine_similarity(query_vec, doc_vectors).flatten()

    best_idx = similarities.argmax()
    confidence = similarities[best_idx]

    if confidence < 0.05:
        return "No relevant support documentation found for this query.", confidence

    return docs[best_idx], confidence


# -------------------------------
# DECISION
# -------------------------------
def decide(risk, confidence):
    if risk == "critical":
        return "escalated"

    if risk == "high":
        return "escalated"

    if confidence < 0.3:
        return "escalated"

    return "replied"


# -------------------------------
# MAIN
# -------------------------------
def main():
    df = pd.read_csv(INPUT_PATH)
    docs = load_docs()

    vectorizer, doc_vectors = build_vectorizer(docs)

    outputs = []
    logs = []

    for i, row in df.iterrows():
        issue = str(row.get("issue") or row.get("Issue") or "")
        subject = str(row.get("subject") or row.get("Subject") or "")

        text = clean_text(issue + " " + subject)

        request_type = classify_request(text)
        product_area = detect_product_area(text)
        risk = assess_risk(text)

        retrieved_doc, confidence = retrieve(text, docs, vectorizer, doc_vectors)

        # ✅ DECIDE FIRST
        status = decide(risk, confidence)

        # ✅ RESPONSE LOGIC
        if status == "escalated":
            response = "This issue involves sensitive or high-risk information and has been escalated to our support team."
        else:
            cleaned = clean_response(retrieved_doc)

            if not cleaned or len(cleaned.strip()) < 10:
                response = "Please refer to the official support documentation for guidance on resolving your issue."
            else:
                response = cleaned

        # ✅ JUSTIFICATION
        justification = (
            f"Detected a {request_type} related to {product_area}. "
            f"Risk level is {risk} with confidence {round(confidence,2)}, "
            f"so the request was {status}."
        )

        outputs.append({
            "status": status,
            "product_area": product_area,
            "response": response,
            "justification": justification,
            "request_type": request_type
        })

        logs.append(f"[{i}] {status} | risk={risk} | conf={round(confidence,2)}")

    # ✅ SAVE OUTPUT (OUTSIDE LOOP)
    pd.DataFrame(outputs).to_csv(OUTPUT_PATH, index=False)

    with open(LOG_PATH, "w") as f:
        f.write("\n".join(logs))

    print("✅ Done! Output + logs generated.")


if __name__ == "__main__":
    main()