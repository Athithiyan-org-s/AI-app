import sys
sys.path.insert(0, '.')

from thinkframe_core import IntentAnalyzer, load_config, MemoryManager
from pathlib import Path
from thinkframe_core.intent import Language

config = load_config(Path('config.json'))
memory = MemoryManager(config, model_manager=None)

conv_id = memory.start_conversation()
print('Conversation ID:', conv_id)

memory.store("User likes Python", layer="conversation", conversation_id=conv_id, role="user")

results = memory.search("Python", conversation_id=conv_id)
print('Search results:', len(results))
print('Results:', results[:3] if results else 'None')

memory.end_conversation(conv_id)
