

### 1. Document Classifier

* **What it does:** Automatically reads text documents and categorizes them into predefined labels (e.g., sorting text into specific topics or themes).
* **How it works:** It uses a mathematical approach called **TF-IDF** (Term Frequency-Inverse Document Frequency) to convert words into numerical values based on how unique they are. It then passes these numbers to a **Linear Support Vector Machine (LinearSVC)** to make the final prediction.
* **Real-World Use Case:** Automatically sorting incoming customer emails into categories like "Billing," "Tech Support," or "Sales," or scanning legal documents to tag them by department.

