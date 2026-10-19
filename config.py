import json
from pathlib import Path

CONFIG_FILE = Path("config.json")

def load_config():

    if not CONFIG_FILE.exists():
        return {
            "assistant_name": "FRIDAY",
            "user_name": "Samriddhi",
            "personality": "friendly",
        }
    try:
        with open(CONFIG_FILE, "r") as file:
            return json.load(file)
        
    except json.JSONDecodeError:
        return{
            "assistant_name": "FRIDAY",
            "user_name": "Samriddhi",
            "personality": "friendly"
        }
def save_config(config):
    with open(CONFIG_FILE, "w") as file:
        json.dump(config, file, indent=4)