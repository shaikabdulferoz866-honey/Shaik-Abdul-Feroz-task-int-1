import json
import unittest
from fastapi.testclient import TestClient
from chatbot import Chatbot, normalize, validate_message, clean_intents, ROOT
from app import app

class TestChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot=Chatbot(); cls.client=TestClient(app)
    def test_normalize(self): self.assertEqual(normalize(' HELLO! https://example.org '),'hello')
    def test_blank(self):
        with self.assertRaises(ValueError): validate_message(' ')
    def test_too_long(self):
        with self.assertRaises(ValueError): validate_message('x'*501)
    def test_invalid_type(self):
        with self.assertRaises(ValueError): validate_message(1)
    def test_no_tokens(self):
        with self.assertRaises(ValueError): validate_message('!!!')
    def test_duplicate(self):
        rows,_,log=clean_intents({'intents':[{'tag':'a','patterns':['Hello','hello',''],'responses':['hi']}]}); self.assertEqual(len(rows),1); self.assertEqual(log,{'duplicates':1,'invalid':1})
    def test_conflict(self):
        with self.assertRaises(ValueError): clean_intents({'intents':[{'tag':t,'patterns':['hello'],'responses':['hi']} for t in ['a','b']]})
    def test_known(self): self.assertEqual(self.bot.reply('track my order')['intent'],'order_status')
    def test_unknown(self): self.assertEqual(self.bot.reply('xyzzy qqqqq')['intent'],'fallback')
    def test_repeat(self): self.assertEqual(self.bot.reply('repeat that','returns')['mode'],'context')
    def test_context_untrusted(self): self.assertEqual(self.bot.reply('repeat that','<script>')['intent'],'fallback')
    def test_health(self): self.assertEqual(self.client.get('/health').json()['status'],'ok')
    def test_api(self): self.assertEqual(self.client.post('/api/chat',json={'message':'return policy'}).json()['intent'],'returns')
    def test_api_invalid(self): self.assertEqual(self.client.post('/api/chat',json={'message':''}).status_code,400)
    def test_api_type(self): self.assertEqual(self.client.post('/api/chat',json={'message':123}).status_code,422)
    def test_home(self): self.assertIn('ShopAssist',self.client.get('/').text)
    def test_split_disjoint(self):
        rows,_,_=clean_intents(json.loads((ROOT/'data/intents.json').read_text())); ev=json.loads((ROOT/'data/evaluation.json').read_text()); x=[normalize(e['text']) for e in ev]; self.assertEqual(len(x),len(set(x))); self.assertFalse(set(x)&{r[0] for r in rows})
if __name__=='__main__': unittest.main()
