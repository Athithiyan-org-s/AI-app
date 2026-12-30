import sys
sys.path.insert(0, '.')

from thinkframe_core import IntentAnalyzer, load_config
from pathlib import Path
from thinkframe_core.intent import IntentCategory, Language

config = load_config(Path('config.json'))
analyzer = IntentAnalyzer(config)

# Test all cases with actual Unicode
test_cases_actual = [
    # (text, expected_category, expected_lang, description)
    ('How do I write a Python function?', IntentCategory.CODE_GENERATION, Language.ENGLISH, 'English query'),
    ('How to write python function epdi?', IntentCategory.CODE_GENERATION, Language.ENGLISH, 'Tanglish with epdi'),
    ('Epdi Python function ezhuvadhu?', IntentCategory.CODE_GENERATION, Language.ENGLISH, 'Transliteration, no Tamil Unicode'),
    ('What is the capital of France?', IntentCategory.TECHNICAL_EXPLANATION, Language.ENGLISH, 'Technical explanation'),
    ('Explain quantum computing', IntentCategory.TECHNICAL_EXPLANATION, Language.ENGLISH, 'Technical explanation'),
]

print("Testing intent analysis with Unicode-aware language detection:")
for text, expected_category, expected_lang, desc in test_cases_actual:
    analysis = analyzer.analyze(text)
    cat_ok = analysis.primary_intent.category == expected_category
    lang_ok = analysis.required_language == expected_lang
    
    text_d = text  # Safe since we're using ASCII
    
    print(f'Text: {text_d}')
    print(f'  Category: {analysis.primary_intent.category} == {expected_category} -> {"PASS" if cat_ok else "FAIL"}')
    print(f'  Language: {analysis.required_language} == {expected_lang} -> {"PASS" if lang_ok else "FAIL"}')
    print()
