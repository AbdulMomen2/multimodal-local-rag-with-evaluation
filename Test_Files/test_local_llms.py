import requests
import os , sys
import json

prompt = "Write a summary of Independence of Bangladesh"

url = "http://localhost:11434/api/generate"

payload = {
    "model" : "deepseek-r1:1.5b",
    "prompt": prompt,
    "stream": False
}

try:
    response = requests.post(url, json=payload)
    response.raise_for_status()  # Raise an error for bad status codes
    data = response.json()
    print("Response from the server:")
    print(json.dumps(data, indent=2))
    print(data.get("response", " "))

except requests.exceptions.RequestException as e:
    print(f"An error occurred: {e}")
    sys.exit(1)