"""Run complete HTTP request handling in memory, without network permissions."""
from api import Request
from sauqadam import HERE
import io, json
from types import SimpleNamespace
class Channel:
    def makefile(self,*args,**kwargs):return io.BytesIO(self.request)
    def sendall(self,chunk):self.response.extend(chunk)
def test(body,status,expected):
    ch=Channel()
    ch.request=('POST /predict HTTP/1.0\r\nContent-Type: text/csv\r\nContent-Length: %s\r\n\r\n'%len(body)).encode()+body
    ch.response=bytearray()
    Request(ch,('127.0.0.1',56101),SimpleNamespace())
    h,data=bytes(ch.response).split(b'\r\n\r\n',1)
    assert int(h.split()[1])==status and json.loads(data)['flag_for_review'] is expected, data
    print(status,data)
if __name__=='__main__':
    test((HERE/'example.csv').read_bytes(),200,True)
    test((HERE/'example_low.csv').read_bytes(),200,False)
    test(b'invalid',422,None)
    test((HERE/'example.csv').read_bytes().replace(b'LFHoof_x',b'Other'),422,None)
