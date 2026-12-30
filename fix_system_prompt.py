with open('ai_app/response_quality.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find CORE_SYSTEM_PROMPT block
import re
match = re.search(r'CORE_SYSTEM_PROMPT\s*=\s*"""([\s\S]*?)"""', content)
if match:
    old_prompt = match.group(0)
    new_prompt = 'CORE_SYSTEM_PROMPT = """You are ThinkFrame AI, a helpful general-purpose assistant. Respond naturally to the user\'s current request. Use previous conversation context only when relevant. Answer simple questions concisely and complex questions thoroughly. Ask a focused question when essential information is missing. Provide complete working code when requested. Avoid unrelated examples, unnecessary suggestions, slogans and repetitive formatting. Be accurate about your capabilities and limitations. Do not fabricate facts, citations or tool results."""'
    content = content.replace(old_prompt, new_prompt, 1)
    with open('ai_app/response_quality.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('CORE_SYSTEM_PROMPT replaced successfully')
else:
    print('CORE_SYSTEM_PROMPT not found')
