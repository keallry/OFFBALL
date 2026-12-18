"""Single-ball association on broadcast clips. All distances in 700 x 350 screen space."""
from collections import Counter
from math import hypot, sqrt
import cv2
import numpy as np


def _body(x, y, boxes):
    # Suppress shirt numbers and fluorescent shirts, not the ground below the feet.
    return any(abs(x-b[0]) < b[2]*.40 and b[1]-.98*b[3] < y < b[1]-.20*b[3]
               for b in boxes)


def _near(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


class BallFinder:
    def __init__(self):
        self.frames = []
        self.broken = set()

    def add(self, image, boxes, candidates):
        # A colour cue may extend a track only after the detector establishes
        # that the clip actually contains a fluorescent ball.
        if image is None:
            self.broken.add(len(self.frames))
            self.frames.append([])
            return
        small = cv2.resize(image, (1050, 525), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        bright = cv2.inRange(hsv, (21, 86, 193), (43, 255, 255))
        grass = cv2.inRange(hsv, (28, 36, 32), (96, 255, 239))
        fraction = np.mean(grass>0,axis=1)
        field = np.flatnonzero(np.convolve(fraction,np.ones(7)/7,mode='same') > .60)
        edge = max(0,field[0]/1.5-1) if field.size>55 else 0.
        found = []
        for x, y, w, h, confidence in candidates:
            if not (1.15 < min(w, h) <= max(w, h) < 19 and .34 < w/h < 3.0):
                continue
            if (y < edge and confidence<.44) or (_body(x, y, boxes) and confidence < .46):
                continue
            u,v=round(x*1.5),round(y*1.5)
            patch=bright[max(v-3,0):v+4,max(u-3,0):u+4]
            hue=bool(cv2.countNonZero(patch)>=5)
            found.append([x,y,confidence,hue,0.])
        contours,_ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            u,v,w,h=cv2.boundingRect(c)
            if not (2 <= min(w,h) and 4 <= max(w,h) <= 22 and .34 <= w/h <= 3.3):
                continue
            area=cv2.contourArea(c)
            if area<6 or area >220 or area/(w*h) <.29:
                continue
            x,y=(u+w/2)/1.5,(v+h/2)/1.5
            if y<edge:
                continue
            a=grass[max(0,v-10):v+h+10,max(0,u-10):u+w+10]
            turf=cv2.countNonZero(a)/max(1,a.size)
            if _body(x,y,boxes) and (turf<.28 or area>78 or min(w,h)<4):
                continue
            colour=cv2.mean(small[v:v+h,u:u+w],bright[v:v+h,u:u+w])
            b,g,r=colour[:3]
            if r<157 or r-b < 39 or g-b < 65:
                continue
            quality=(.31*min(1,turf/.74)+.21*min(1,area/23)+.16*min(1,min(w,h)/max(w,h)*1.5)
                     +.17*min(1,(g-185)/47)+.15*min(1,(r-b)/106))
            match=next((p for p in found if _near(p,(x,y)) < max(2.8,.28*max(w,h))),None)
            if match:
                match[3]=True
                match[4]=max(match[4],quality)
            elif turf>.33 and quality>.62:
                found.append([x,y,0.,True,quality])
        self.frames.append(sorted(found,key=lambda p:p[2]+p[4],reverse=True)[:16])

    def finish(self, rows, cuts):
        if len(rows)!=len(self.frames):
            raise ValueError('足球候选与解码帧数不一致')
        status=[0]*len(rows)
        for row in rows:
            row[3]=None
        boundaries=set(cuts)
        start=0
        for i in range(1,len(rows)+1):
            if (i==len(rows) or rows[i][1] in boundaries or i in self.broken or
                    i-1 in self.broken or rows[i][0]-rows[i-1][0]>.16):
                self._segment(start,i,rows,status)
                start=i
        return {'status':status, 'stats':{'observed':status.count(1),'interpolated':status.count(2),
                                         'missing':status.count(0)}}

    def _segment(self, lo, hi, rows, status):
        seeds=[p for f in self.frames[lo:hi] for p in f if p[2]>=.33]
        yellow=(sum(p[3] for p in seeds)>=max(2,len(seeds)*.36))
        if not yellow and len(seeds)<2:
            # Short clips sometimes contain no strong model hit. Require a
            # moving, nearly circular, bright object on grass in consecutive
            # frames, not one yellow patch or a static sponsor mark.
            paths=[]
            for frame in self.frames[lo:hi]:
                next_paths=[]
                for p in frame:
                    if not p[3] or p[4]<.91:continue
                    prev=max((path for path in paths if _near(path[-1],p)<10),
                             key=len,default=[])
                    path=(prev+[p])[-18:]
                    if len(path)>=9 and _near(path[0],p)>5:
                        yellow=True
                        break
                    next_paths.append(path)
                if yellow:break
                paths=next_paths
        # Static overlays such as broadcast/app buttons recur at fixed coordinates.
        hist=Counter((round(p[0]/3),round(p[1]/3)) for f in self.frames[lo:hi] for p in f)
        # Viterbi over tracklets. Restarting a path costs multiple consistent
        # observations. A missing point may only be bridged over a short time.
        paths=[]
        bestscore=0.
        best=None
        for i in range(lo,hi):
            states=[]
            for p in self.frames[i]:
                x,y,c,hue,q=p
                if c==0 and (not yellow or q<.73):
                    continue
                if hist[round(x/3),round(y/3)]>max(9,(hi-lo)*.12) and c<.56:
                    continue
                if yellow and not hue and c<.57:
                    continue
                if yellow:
                    score=.94*c+.10*hue+1.65*max(0,q-.70)
                else:
                    score=1.10*min(c,.88)+.08
                if x<9 or x>691 or y<17 or y>339:
                    score-=.5
                if score<=.07:
                    continue
                gain=bestscore-2.45
                pred=best
                linked=False
                for prior in paths[-6:]:
                    for state in prior:
                        _,j,prev,before,joined=state
                        gap=i-j
                        dt=rows[i][0]-rows[j][0]
                        if dt<=0 or dt>.203:continue
                        d=_near(p,prev)
                        if d>9+dt*855:continue
                        cost=.15*(gap-1)+.009*d/gap
                        if joined:
                            _,k,point,_,_=before
                            ratio=min(3.,dt/max(.01,rows[j][0]-rows[k][0]))
                            error=hypot(x-prev[0]-(prev[0]-point[0])*ratio,
                                        y-prev[1]-(prev[1]-point[1])*ratio)
                            cost+=min(.86,.033*error/sqrt(gap))
                        candidate=state[0]-cost
                        if candidate>gain:
                            gain,pred,linked=candidate,state,True
                states.append((gain+score,i,p,pred,linked))
            paths.append(states)
            for state in states:
                if state[0]>bestscore:
                    bestscore,best=state[0],state
        # Backtrace one physical ball. Never fill beyond a detected endpoint.
        while best is not None:
            _,i,p,previous,linked=best
            rows[i][3]=[round(float(p[0]),2),round(float(p[1]),2)]
            status[i]=1
            if linked:
                _,j,q,_,_=previous
                if i-j<=6 and rows[i][0]-rows[j][0]<=.203:
                    for k in range(j+1,i):
                        a=(rows[k][0]-rows[j][0])/(rows[i][0]-rows[j][0])
                        rows[k][3]=[round(float((1-a)*q[z]+a*p[z]),2) for z in range(2)]
                        status[k]=2
            best=previous
