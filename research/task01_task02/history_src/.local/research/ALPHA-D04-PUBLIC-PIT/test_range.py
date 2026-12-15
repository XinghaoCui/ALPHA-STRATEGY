from pathlib import Path
import tempfile,io,json,os
from unittest.mock import patch
import fetch
class Response(io.BytesIO):
 def __init__(self,code,body,**kwargs):
  super().__init__(body);self.status=code;self.headers={'ETag':'"sample"','Content-Length':str(len(body)),**kwargs}
def run():
 with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
  fetch.root=Path(tmp);fetch.log=Path(tmp)/'sample.jsonl'
  route='https://www.sec.gov/Archives/example.txt'
  responses=[Response(200,b'abc',**{'Content-Length':'6'}),Response(206,b'def',**{'Content-Range':'bytes 3-5/6'})]
  def serve(req,timeout):
   if len(responses)==1:assert req.get_header('Range')=='bytes=3-'
   return responses.pop(0)
  with patch.object(fetch.client,'open',side_effect=serve),patch.object(fetch.time,'sleep'):
   assert fetch.get(route)==fetch.get(route)==b'abcdef'
   assert sum(json.loads(v)['bytes'] for v in fetch.log.read_text().splitlines())==6
 print('offline range PASS')
if __name__=='__main__':run()
