import io
import json
import tempfile
import unittest
from pathlib import Path
from thinkframe import (Memory, Companion, calculate, direct_answer, choose_mode,
                        clean_sources, build_request, ollama_stream, FAST_MODEL, DEEP_MODEL)

class MathTests(unittest.TestCase):
    def test_multiply(self): self.assertEqual(calculate('157*249'), '39093')
    def test_fraction(self): self.assertEqual(calculate('1/3+1/6'), '1/2')
    def test_decimal(self): self.assertEqual(calculate('0.1+0.2'), '3/10')
    def test_power(self): self.assertEqual(calculate('2^10'), '1024')
    def test_negative(self): self.assertEqual(calculate('(-2)^3'), '-8')
    def test_unicode(self): self.assertEqual(calculate('12×3÷2'), '18')
    def test_percent(self): self.assertEqual(direct_answer('What is 15% of 2000?'), '300')
    def test_letters(self): self.assertEqual(direct_answer('How many letters r are in strawberry?'), '3')
    def test_not_expression(self): self.assertIsNone(direct_answer('Explain neural networks'))
    def test_reject_exec(self):
        with self.assertRaises(ValueError): calculate('__import__("os")')
    def test_reject_power(self):
        with self.assertRaises(ValueError): calculate('2^10000')
    def test_zero_division(self):
        with self.assertRaises(ZeroDivisionError): calculate('1/0')
    def test_reject_floor_div(self):
        with self.assertRaises(ValueError): calculate('5//2')
    def test_invalid(self):
        with self.assertRaises(ValueError): calculate('5+*3')

class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.path = Path(self.temp.name)/'m.db'; self.mem = Memory(self.path)
    def tearDown(self): self.mem.close(); self.temp.cleanup()
    def test_persist(self):
        self.mem.remember(' Project ', 'ThinkFrame'); self.mem.close(); self.mem = Memory(self.path)
        self.assertEqual(self.mem.recall('PROJECT'), 'ThinkFrame')
    def test_update(self):
        self.mem.remember('project','a'); self.mem.remember('project','b'); self.assertEqual(self.mem.recall('project'),'b')
    def test_delete(self):
        self.mem.remember('name','x'); self.assertTrue(self.mem.forget('name')); self.assertIsNone(self.mem.recall('name'))
    def test_missing(self): self.assertIsNone(self.mem.recall('unknown'))
    def test_relevance(self):
        self.mem.remember('project','ThinkFrame'); self.mem.remember('city','Erode')
        self.assertEqual(self.mem.relevant('Describe my project'),[{'key':'project','value':'ThinkFrame'}])
    def test_invalid_key(self):
        with self.assertRaises(ValueError): self.mem.remember("'; DROP TABLE memory",'x')
    def test_value_limit(self):
        with self.assertRaises(ValueError): self.mem.remember('x','x'*501)

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory(':memory:'); self.out=[]; self.calls=[]; self.queries=[]
        def stream(payload,emit):
            self.calls.append(payload); emit('Test answer'); return 'Test answer', {'done':True, 'eval_count':6, 'eval_duration':1000000000}
        def search(q):
            self.queries.append(q); return [{'title':'Test','url':'https://example.org','snippet':'Test evidence'}]
        self.app=Companion(self.mem,self.out.append,stream,search)
    def tearDown(self): self.mem.close()
    def test_fast(self):
        self.app.run_turn('Hello'); self.assertEqual(self.calls[-1]['model'],FAST_MODEL); self.assertFalse(self.calls[-1]['think'])
    def test_deep(self):
        self.app.run_turn('Prove the theorem'); self.assertEqual(self.calls[-1]['model'],DEEP_MODEL); self.assertTrue(self.calls[-1]['think'])
    def test_override(self):
        self.app.run_turn('/mode fast'); self.app.run_turn('Prove this'); self.assertFalse(self.calls[-1]['think'])
    def test_math_bypass(self):
        self.app.run_turn('What is 157 * 249?'); self.assertIn('39093',''.join(self.out)); self.assertFalse(self.calls)
    def test_recall_bypass(self):
        self.app.run_turn('/remember project = ThinkFrame'); self.app.run_turn('What is my project?'); self.assertIn('ThinkFrame',''.join(self.out)); self.assertFalse(self.calls)
    def test_memory_context(self):
        self.app.run_turn('/remember project = ThinkFrame'); self.app.run_turn('Describe my project'); self.assertIn('ThinkFrame',self.calls[-1]['messages'][-1]['content'])
    def test_new(self):
        self.app.run_turn('Hi'); self.app.run_turn('/new'); self.assertFalse(self.app.history)
    def test_web_privacy(self):
        self.app.run_turn('/remember project = PrivateProject'); self.app.run_turn('My project is confidential'); self.app.run_turn('/web public AI news')
        self.assertEqual(self.queries,['public AI news']); self.assertNotIn('PrivateProject',json.dumps(self.calls[-1])); self.assertNotIn('confidential',json.dumps(self.calls[-1])); self.assertIn('https://example.org',''.join(self.out))
    def test_web_failure(self):
        def fail(q): raise TimeoutError()
        self.app.search=fail; self.app.run_turn('/web current news'); self.assertFalse(self.calls); self.assertIn('search failed',''.join(self.out))
    def test_web_no_results(self):
        self.app.search=lambda q: []; self.app.run_turn('/web current news'); self.assertFalse(self.calls)
    def test_explicit_only(self):
        self.app.run_turn('latest news'); self.assertFalse(self.queries)
    def test_history(self):
        self.app.run_turn('Hello'); self.app.run_turn('Continue'); self.assertIn('Hello',json.dumps(self.calls[-1]))
    def test_quit(self): self.assertFalse(self.app.run_turn('/quit'))
    def test_bad_mode(self):
        with self.assertRaises(ValueError): self.app.run_turn('/mode turbo')
    def test_source_filter(self):
        results=clean_sources([{'href':'javascript:alert(1)'},{'href':'https://example.org','title':'x'},{'href':'https://example.org'},{'href':'https://user:pass@example.com'},{'href':'https://bad host'}]); self.assertEqual(len(results),1)
    def test_length_limit(self):
        with self.assertRaises(ValueError): build_request('x'*3000,'deep',[],[])
    def test_stream(self):
        class Opener:
            def open(self,request,timeout):
                assert request.full_url=='http://127.0.0.1:11434/api/chat'
                return io.BytesIO(b'{"message":{"thinking":"hidden"},"done":false}\n{"message":{"content":"Hello"},"done":false}\n{"message":{"content":"!"},"done":true,"eval_count":2}\n')
        out=[]; answer,metrics=ollama_stream({},out.append,Opener()); self.assertEqual(answer,'Hello!'); self.assertNotIn('hidden',''.join(out)); self.assertEqual(metrics['eval_count'],2)
    def test_stream_truncated(self):
        class Opener:
            def open(self,*args,**kwargs): return io.BytesIO(b'{"message":{"content":"partial"}}\n')
        with self.assertRaises(RuntimeError): ollama_stream({},lambda x: None,Opener())

if __name__=='__main__': unittest.main()
