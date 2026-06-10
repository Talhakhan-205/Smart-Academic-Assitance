from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import numpy as np

app = Flask(__name__)

def load_knowledge_base():
    documents = []
    kb_path = 'knowledge_base'
    
    if not os.path.exists(kb_path):
        print("ERROR: knowledge_base folder not found!")
        return documents
    
    for file in os.listdir(kb_path):
        if file.endswith('.txt'):
            file_path = os.path.join(kb_path, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append(content)
                print("Loaded: " + file)
    
    print("Total documents loaded: " + str(len(documents)))
    return documents

print("Starting Smart Academic Assistant...")
documents = load_knowledge_base()

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.8,
    min_df=1,
    lowercase=True
)

print("Creating TF-IDF vectors...")
try:
    tfidf_matrix = vectorizer.fit_transform(documents)
    print("TF-IDF vectors created successfully!")
except Exception as e:
    print("ERROR: " + str(e))
    tfidf_matrix = None

def answer_question(question):
    if not question or len(question.strip()) == 0:
        return "Please ask a valid question!", 0, False
    
    if tfidf_matrix is None or len(documents) == 0:
        return "Knowledge base is empty. Please add documents.", 0, False
    
    try:
        question_vector = vectorizer.transform([question])
        similarity_scores = cosine_similarity(question_vector, tfidf_matrix)[0]
        best_match_idx = np.argmax(similarity_scores)
        confidence = similarity_scores[best_match_idx]
        
        if confidence < 0.1:
            return "Sorry, I could not find relevant information.", confidence, False
        
        answer_text = documents[best_match_idx][:500]
        return answer_text, confidence, True
        
    except Exception as e:
        return "Error: " + str(e), 0, False

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    try:
        data = request.json
        question = data.get('question', '')
        answer, confidence, found = answer_question(question)
        
        return jsonify({
            'answer': answer,
            'confidence': round(float(confidence), 3),
            'found': found
        })
    except Exception as e:
        return jsonify({
            'answer': 'Error: ' + str(e),
            'confidence': 0,
            'found': False
        })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'documents_loaded': len(documents),
        'message': 'Smart Academic Assistant is ready!'
    })

if __name__ == '__main__':
    print("\nSMART ACADEMIC ASSISTANT IS RUNNING!")
    print("Open browser and go to: http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    app.run(debug=True, port=5000)