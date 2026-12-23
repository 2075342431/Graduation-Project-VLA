from field import *
import socket
def request(frame):
    with socket.socket(socket.AF_UNIX) as c:
        c.settimeout(25);c.connect(str(home/'image.sock'))
        c.sendall((json.dumps(dict(localize=str(frame)))+'\n').encode())
        return np.array(json.loads(c.makefile('rb').readline())['dist'])
class Reloc(Field):
    def __init__(self,case):
        super().__init__(case);self.hist=[]
    def update(self,d):
        self.hist=(self.hist+[d])[-3:]
        def cost(i):
            r=self.records[i]
            return .24*math.hypot(r['x']-self.x,r['y']-self.y)+.32*abs(math.remainder(r['yaw']-self.yaw,math.tau))+np.mean([x[max(0,i-k)] for k,x in enumerate(reversed(self.hist))])
        i=min(range(self.end+1),key=cost)
        r=self.records[i];gap=math.hypot(r['x']-self.x,r['y']-self.y)
        h=math.remainder(r['yaw']-self.yaw,math.tau)
        reset=False
        if self.last is not None and abs(i-self.last)>4:
            old=self.records[self.last]
            stale=math.hypot(old['x']-self.x,old['y']-self.y)>1.8
            if stale and gap<1.0 and abs(h)<.6 and d[i]<.28 and len(self.hist)==3:
                self.last=i;reset=True
        return dict(anchor=i,confidence=1-d[i],corrected=reset)
    def query(self,frame):
        extra=self.update(request(frame))
        return dict(super().query(frame),**extra)
