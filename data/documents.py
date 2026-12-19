"""Small sample knowledge base used by the demo (replace with your own docs)."""

DOCUMENTS = {
    "internship-guide": (
        "A mandatory internship in France is covered by a convention de stage "
        "signed by the student, the school and the company. The convention "
        "defines the mission, duration, supervisor and gratification. "
        "Internships longer than two months must be paid a minimum monthly "
        "gratification set by law. The student remains enrolled at the "
        "school during the internship and a final report is usually required."
    ),
    "machine-learning": (
        "Supervised learning trains a model on labelled examples to predict "
        "an output. Regression predicts continuous values such as price or "
        "lifetime value. Classification predicts categories such as delayed "
        "or not delayed. Models are evaluated on a held-out test set that "
        "was not used during training, using metrics such as MAE, R2, "
        "accuracy and AUC."
    ),
    "rag-explained": (
        "Retrieval Augmented Generation combines a search system with a "
        "language model. Documents are split into chunks, converted into "
        "vectors and stored in an index. For a question, the most relevant "
        "chunks are retrieved and placed into the prompt as context. This "
        "grounds the answer in source documents and allows citations, which "
        "reduces hallucination compared with asking the model alone."
    ),
}
