from flask import Flask, render_template, request, jsonify, Response
import requests
import json
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "codellama:13b"  # Change this to your preferred model

class OllamaClient:
    def __init__(self, base_url=OLLAMA_BASE_URL):
        self.base_url = base_url
    
    def is_ollama_running(self):
        """Check if Ollama is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def get_available_models(self):
        """Get list of available models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                data = response.json()
                return [model['name'] for model in data.get('models', [])]
            return []
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching models: {e}")
            return []
    
    def chat_stream(self, model, messages, temperature=0.7):
        """Stream chat responses from Ollama"""
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature
            }
        }
        
        try:
            response = requests.post(url, json=payload, stream=True, timeout=60)
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line.decode('utf-8'))
                        if 'message' in chunk and 'content' in chunk['message']:
                            yield chunk['message']['content']
                        if chunk.get('done', False):
                            break
                    except json.JSONDecodeError:
                        continue
                        
        except requests.exceptions.RequestException as e:
            logger.error(f"Error in chat stream: {e}")
            yield f"Error: Unable to connect to Ollama. Please ensure Ollama is running."

# Initialize Ollama client
ollama_client = OllamaClient()

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template('Test.html')

@app.route('/api/status')
def status():
    """Check Ollama status and available models"""
    is_running = ollama_client.is_ollama_running()
    models = ollama_client.get_available_models() if is_running else []
    
    return jsonify({
        'status': 'running' if is_running else 'stopped',
        'models': models,
        'default_model': DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else None)
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    data = request.json
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    message = data.get('message', '').strip()
    model = data.get('model', DEFAULT_MODEL)
    temperature = data.get('temperature', 0.7)
    conversation_history = data.get('history', [])
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    # Check if Ollama is running
    if not ollama_client.is_ollama_running():
        return jsonify({'error': 'Ollama is not running. Please start Ollama first.'}), 503
    
    # Prepare messages for Ollama
    messages = conversation_history + [{"role": "user", "content": message}]
    
    def generate():
        """Generator function for streaming responses"""
        try:
            full_response = ""
            for chunk in ollama_client.chat_stream(model, messages, temperature):
                full_response += chunk
                yield f"data: {json.dumps({'chunk': chunk, 'done': False})}\n\n"
            
            # Send final message with complete response
            yield f"data: {json.dumps({'chunk': '', 'done': True, 'full_response': full_response})}\n\n"
            
        except Exception as e:
            logger.error(f"Error in chat generation: {e}")
            yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"
    
    return Response(generate(), mimetype='text/plain')

@app.route('/api/models')
def get_models():
    """Get available models"""
    models = ollama_client.get_available_models()
    return jsonify({'models': models})

if __name__ == '__main__':
    print("Starting Ollama Web Chat Interface...")
    print("Make sure Ollama is running on localhost:11434")
    print("You can start Ollama by running: ollama serve")
    app.run(debug=True, host='0.0.0.0', port=5000)