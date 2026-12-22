"""Optional command-line entry point for the VisionMate voice assistant."""
from object_memory.database import create_database
from voice_assistant.voice_controller import start_voice_assistant

if __name__ == "__main__":
    create_database()
    start_voice_assistant()
