from flask import Flask, request, jsonify
from langgraph.graph import StateGraph
from src.main import builder, GraphState  # Import your graph builder and TypedDict

app = Flask(__name__)

# Compile the graph
graph = builder.compile()

@app.route('/query', methods=['POST'])
def handle_query():
    data = request.json
    if 'query' not in data:
        return jsonify({'error': 'Query not provided'}), 400

    initial_state: GraphState = {
        'query': data['query'],
        'docs': [],
        'summary': '',
        'analysis': '',
        'recommendation': '',
        'report': '',
        'node': '',
        'conv': '',
        'best_instance': '',
        'collection': '',
        'retrieved_info': [],
        'response': ''
    }

    try:
        final_state = graph.invoke(initial_state)
        return jsonify({'response': final_state['response']})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
