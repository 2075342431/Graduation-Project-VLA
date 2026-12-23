import math
def decode(a):
    dx,dy,hx,hy=map(float,a[4])
    assert all(math.isfinite(p) for p in [dx,dy,hx,hy])
    dx*=.1;dy*=.1
    v=max(0,min(.5,dx*3))
    w=3*(math.atan(dy/dx) if abs(dx)>=1e-8 else math.atan2(hy,hx) if abs(dy)<1e-8 else math.copysign(math.pi/2,dy))
    w=max(-1,min(1,w))
    if v>.3 and abs(w)<=.001:w=0.
    scale=max(1,v/.3,abs(w)/.3)
    return dict(v=v/scale,w=w/scale,bearing=math.degrees(math.atan2(dy,dx)))
