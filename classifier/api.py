"""Local single-CSV HTTP endpoint for prototyping. Uses Python's standard library."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import io, json, csv
from sauqadam import predict
class Request(BaseHTTPRequestHandler):
    def reply(self,code,data):
        b=json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_POST(self):
        if self.path!='/predict': return self.reply(404,{'error':'Use POST /predict'})
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=2_000_000: raise ValueError('Expected 1 to 2000000 bytes')
            body=self.rfile.read(n).decode('utf-8-sig')
            result=predict(io.StringIO(body))
        except (ValueError,TypeError,KeyError,OverflowError, csv.Error) as e:
            return self.reply(422,{'error':str(e)[:150],'flag_for_review':None})
        self.reply(200,result)
if __name__=='__main__':
    print('POST http://127.0.0.1:8093/predict',flush=True)
    HTTPServer(('127.0.0.1',8093),Request).serve_forever()
