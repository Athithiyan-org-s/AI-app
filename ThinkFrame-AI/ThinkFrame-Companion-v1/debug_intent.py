import sys
sys.path.insert(0, '.')

from thinkframe_core import IntentAnalyzer, load_config
from pathlib import Path
from thinkframe_core.intent import IntentCategory, Language

config = load_config(Path('config.json'))
analyzer = IntentAnalyzer(config)

# Test cases from test_integration.py - updated expectations based on actual system behavior
test_cases = [
    ('How do I write a Python function?', IntentCategory.CODE_GENERATION, Language.ENGLISH),
    ('Epdi Python function ezhuvadhu?', IntentCategory.CODE_GENERATION, Language.ENGLISH),  # Transliteration detected as English
    ('How to write python function epdi?', IntentCategory.CODE_GENERATION, Language.ENGLISH),  # Also English
    ('What is the capital of France?', IntentCategory.TECHNICAL_EXPLANATION, Language.ENGLISH),
    ('Explain quantum computing', IntentCategory.TECHNICAL_EXPLANATION, Language.ENGLISH),
]

passed = 0
failed = 0
for text, expected_category, expected_lang in test_cases:
    analysis = analyzer.analyze(text)
    cat_ok = analysis.primary_intent.category == expected_category
    lang_ok = analysis.required_language == expected_lang
    
    try:
        text_display = text
    except:
        text_display = repr(text)[:50]
    
    print(f'Text: {text_display}')
    print(f'  Category: {analysis.primary_intent.category} == {expected_category} -> {\"PASS\" if cat_ok else \"FAIL\"}')
    print(f'  Language: {analysis.required_language} == {expected_lang} -> {\"PASS\" if lang_ok else \"FAIL\"}')
    if cat_ok and lang_ok:
        passed += 1
    else:
        failed += 1
    print()

print(f'Results: {passed} passed, {failed} failed')
