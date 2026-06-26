from dotenv import load_dotenv
load_dotenv()
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from langgraph_app.workflow import build_workflow
import yaml

def main():
    load_dotenv()
    with open("config/settings.yaml") as f:
        config = yaml.safe_load(f)
    graph = build_workflow(config)

    initial_state = {
        "csv_text": "",
        "llm_analysis": ""
    }
    result = graph.invoke(initial_state)

    if result:
        print("CSV received:")
        print(result.get('csv_text'))
        print("\nLLM Analysis:\n")
        print(result.get('llm_analysis', 'No analysis generated.'))
    else:
        print("No result returned from the workflow.")

if __name__ == "__main__":
    main()
