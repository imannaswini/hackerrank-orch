# 🧠 Multi-Domain Support Triage Agent

A terminal-based intelligent support triage system built for the **HackerRank Orchestrate Challenge**.
This agent processes support tickets across multiple domains and determines whether to respond or escalate based on risk and confidence.

---

## 🚀 Overview

This system simulates a real-world support triage pipeline by:

* Understanding user queries
* Classifying request types
* Identifying product areas
* Assessing risk levels
* Retrieving relevant documentation
* Making safe decisions (reply vs escalate)

---

## 🏗️ Architecture

The system follows a modular pipeline:

1. **Input Processing**

   * Reads support tickets from CSV
   * Cleans and normalizes text

2. **Classification**

   * Determines request type:

     * `product_issue`
     * `bug`
     * `feature_request`

3. **Product Area Detection**

   * Maps queries to domains:

     * `payments`
     * `authentication`
     * `assessments`
     * `api`
     * `security`
     * `general`

4. **Risk Assessment**

   * Classifies risk levels:

     * `low`
     * `high`
     * `critical`

5. **Retrieval (Core Component)**

   * Uses **TF-IDF vectorization**
   * Computes similarity using cosine similarity
   * Retrieves most relevant support document chunk

6. **Decision Engine**

   * Escalates:

     * All `critical` risk cases
     * All `high` risk cases
     * Low-confidence retrievals (< 0.3)
   * Replies otherwise

7. **Response Generation**

   * Cleans retrieved content
   * Removes metadata and markdown noise
   * Provides concise, grounded answers

---

## ⚙️ Design Choices

### 🔍 Why TF-IDF?

* Deterministic and reproducible
* Ensures responses are grounded in the provided corpus
* Avoids hallucination

### 🧠 Why Rule-Based Classification?

* Transparent and explainable
* Easy to debug and tune
* Suitable for constrained domains

### ⚖️ Why Strict Escalation?

* Prioritizes safety over incorrect responses
* Ensures sensitive cases (fraud, payments, security) are handled carefully

---

## 📊 Output Format

For each ticket, the system generates:

| Column          | Description              |
| --------------- | ------------------------ |
| `status`        | `replied` or `escalated` |
| `product_area`  | Detected domain          |
| `response`      | Generated answer         |
| `justification` | Explanation of decision  |
| `request_type`  | Classification type      |

---

## 📁 Project Structure

```
code/
 └── main.py

data/                      # Support corpus (excluded from submission)
support_tickets/
 └── support_issues.csv

output.csv                 # Generated predictions
log.txt                    # Execution logs
```

---

## ▶️ How to Run

```bash
cd code
python main.py
```

This will generate:

* `output.csv`
* `log.txt`

---

## ⚠️ Limitations

* Rule-based classification may miss edge cases
* TF-IDF lacks deep semantic understanding
* Multi-intent queries are not fully handled

---

## 🔮 Future Improvements

* Use embeddings (e.g., sentence transformers) for better retrieval
* Add multi-intent query splitting
* Improve classification using ML models
* Introduce feedback loop for learning

---

## ✅ Key Highlights

* Fully corpus-grounded (no hallucination)
* Safety-first decision making
* Deterministic and reproducible
* Modular and extensible design

---

## 🏁 Conclusion

This system demonstrates a practical approach to building a support triage agent that balances **accuracy, safety, and explainability**, making it suitable for real-world deployment scenarios.

---
