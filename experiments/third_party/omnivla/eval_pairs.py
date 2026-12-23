import json,socket
with socket.socket(socket.AF_UNIX) as c:
    c.settimeout(120)
    c.connect('image.sock')
    c.sendall(b'{"evaluate":true}\n')
    assert json.loads(c.makefile('rb').readline())['ok']
