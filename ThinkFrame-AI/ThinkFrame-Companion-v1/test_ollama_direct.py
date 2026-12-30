import asyncio
import httpx

async def test_ollama(model, message, think=False):
    async with httpx.AsyncClient(timeout=120.0) as client:
        payload = {
            'model': model,
            'messages': [{'role': 'user', 'content': message}],
            'stream': False,
            'think': think,
            'options': {'num_predict': 512, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'num_ctx': 4096},
            'keep_alive': '5m',
        }
        resp = await client.post('http://127.0.0.1:11434/api/chat', json=payload)
        return resp.json()

async def main():
    # Test both
    print('Testing 2+2553 with tfm-8b...')
    result = await test_ollama('tfm-8b:latest', '2+2553', think=False)
    content = result.get("message", {}).get("content", "")
    # Handle encoding for Windows console
    safe_content = content.encode('ascii', 'replace').decode('ascii')
    print(f'Response: {safe_content[:200]}')

    print()
    print('Testing hi with tfm-8b...')
    result = await test_ollama('tfm-8b:latest', 'hi', think=False)
    content = result.get("message", {}).get("content", "")
    # Handle encoding for Windows console
    safe_content = content.encode('ascii', 'replace').decode('ascii')
    print(f'Response: {safe_content[:200]}')

if __name__ == '__main__':
    asyncio.run(main())