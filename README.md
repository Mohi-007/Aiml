

### 1. Document Classifier

* **What it does:** Automatically reads text documents and categorizes them into predefined labels (e.g., sorting text into specific topics or themes).
* **How it works:** It uses a mathematical approach called **TF-IDF** (Term Frequency-Inverse Document Frequency) to convert words into numerical values based on how unique they are. It then passes these numbers to a **Linear Support Vector Machine (LinearSVC)** to make the final prediction.
* **Real-World Use Case:** Automatically sorting incoming customer emails into categories like "Billing," "Tech Support," or "Sales," or scanning legal documents to tag them by department.

### 2. Retrieval-Augmented Generation (RAG) Chatbot

* **What it does:** A smart AI assistant that answers questions accurately using your own private company documents, without leaking or hallucinating random information.
* **How it works:** When a user asks a question, the system acts like a hyper-fast search engine. It converts the query into a math vector, scans an in-memory vector database (**ChromaDB**) to pull the most relevant snippets of text, and feeds those snippets to **OpenAI's GPT-4o-mini** to write a perfectly grounded answer.
* **Real-World Use Case:** Building an internal HR bot where employees can ask, *"What is our policy on parental leave?"* and get an instant answer directly sourced from the employee handbook.

### 3. Image Prediction API

* **What it does:** A production-ready web service endpoint that accepts image uploads, processes them instantly, and returns the top three most likely objects found in the image along with percentage confidence scores.
* **How it works:** It hosts a web server using **FastAPI** and **Uvicorn**. When an image is uploaded, **PyTorch** passes it through a deep learning model called **ResNet50** (a neural network pre-trained on millions of real-world images) to identify objects out of 1,000 possible categories.
* **Real-World Use Case:** E-commerce platforms automatically tagging user-uploaded product images, or mobile apps identifying plants, cars, or food from a camera snapshot.
