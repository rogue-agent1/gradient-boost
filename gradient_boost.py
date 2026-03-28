#!/usr/bin/env python3
"""Gradient Boosting — zero-dep implementation."""
import math, random

def mse(y,p): return sum((yi-pi)**2 for yi,pi in zip(y,p))/len(y)

class Stump:
    def __init__(self): self.f=0;self.v=0;self.left=0;self.right=0
    def predict(self,x): return self.left if x[self.f]<=self.v else self.right

def fit_stump(X, residuals):
    best=float('inf'); s=Stump()
    for f in range(len(X[0])):
        vals=sorted(set(r[f] for r in X))
        for i in range(len(vals)-1):
            v=(vals[i]+vals[i+1])/2
            li=[r for x,r in zip(X,residuals) if x[f]<=v]
            ri=[r for x,r in zip(X,residuals) if x[f]>v]
            if not li or not ri: continue
            lm=sum(li)/len(li); rm=sum(ri)/len(ri)
            err=sum((r-lm)**2 for r in li)+sum((r-rm)**2 for r in ri)
            if err<best: best=err; s.f=f; s.v=v; s.left=lm; s.right=rm
    return s

class GradientBoosting:
    def __init__(self, n_estimators=50, lr=0.1):
        self.n_est=n_estimators; self.lr=lr; self.trees=[]; self.base=0
    def fit(self, X, y):
        self.base=sum(y)/len(y); preds=[self.base]*len(y)
        for _ in range(self.n_est):
            residuals=[yi-pi for yi,pi in zip(y,preds)]
            tree=fit_stump(X,residuals); self.trees.append(tree)
            preds=[p+self.lr*tree.predict(x) for p,x in zip(preds,X)]
    def predict(self, X):
        return [self.base+sum(self.lr*t.predict(x) for t in self.trees) for x in X]

if __name__=="__main__":
    random.seed(42)
    X=[[x/10] for x in range(100)]
    y=[math.sin(x[0])+random.gauss(0,0.1) for x in X]
    gb=GradientBoosting(n_estimators=100,lr=0.3); gb.fit(X,y)
    preds=gb.predict(X)
    print(f"MSE: {mse(y,preds):.6f}")
    for i in range(0,100,20): print(f"  x={X[i][0]:.1f} true={y[i]:.3f} pred={preds[i]:.3f}")
