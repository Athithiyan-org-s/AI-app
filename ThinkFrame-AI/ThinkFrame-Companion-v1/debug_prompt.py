import sys
sys.path.insert(0, '.')

from thinkframe_core import IntentAnalyzer, load_config, PromptEngine
from pathlib import Path
from thinkframe_core.intent import IntentCategory, Language

config = load_config(Path('config.json'))
analyzer = IntentAnalyzer(config)
builder = PromptEngine()

# Test case from test_integration.py
analysis = analyzer.analyze("Write a Python hello world")
print('Analysis primary intent:', analysis.primary_intent.category)
print('Analysis required language:', analysis.required_language)

prompt = builder.build_system_prompt(analysis=analysis)
print('Prompt built:', repr(prompt[:100]))
print('Python in prompt:', 'Python' in prompt)
print('hello world in prompt (lower):', 'hello world' in prompt.lower())
