from flask import Flask, request, jsonify
from transformers import pipeline
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

# Load the trained model and tokenizer
model_path = "./bert_sentiment_model"
sentiment_pipeline = pipeline("text-classification", model=model_path, tokenizer=model_path)

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    API endpoint to analyze sentiment of a review.
    """
    data = request.json
    review = data.get('review', '')

    if not review:
        return jsonify({'error': 'Review text is required'}), 400

    # Perform sentiment analysis
    result = sentiment_pipeline(review)[0]

    # Map label to sentiment
    label_to_sentiment = {
        "LABEL_0": "Negative",
        "LABEL_1": "Positive",
        "LABEL_2": "Neutral"
    }

    sentiment = label_to_sentiment.get(result['label'], 'Unknown')
    confidence = result['score']

    return jsonify({
        'sentiment': sentiment,
        'confidence': confidence
    })

if __name__ == '__main__':
    # Explicitly disable debug mode and bind to 0.0.0.0
    app.run(host='0.0.0.0', port=5000, debug=False)
