#!/usr/bin/env python3
"""Gradient Boosting regressor from scratch."""
import sys,json,random

def mean(v): return sum(v)/len(v) if v else 0

class Stump:
    def __init__(self): self.j=0;self.th=0;self.left=0;self.right=0
    def fit(self, X, residuals):
        n,d=len(X),len(X[0]); best_loss=float('inf')
        for j in range(d):
            vals=sorted(set(r[j] for r in X))
            for th in vals:
                l=[residuals[i] for i in range(n) if X[i][j]<th]
                r=[residuals[i] for i in range(n) if X[i][j]>=th]
                if not l or not r: continue
                loss=sum((x-mean(l))**2 for x in l)+sum((x-mean(r))**2 for x in r)
                if loss<best_loss:
                    best_loss=loss;self.j=j;self.th=th;self.left=mean(l);self.right=mean(r)
    def predict(self, x):
        return self.left if x[self.j]<self.th else self.right

def gbr(X, y, n_trees=50, lr=0.1):
    f0 = mean(y); trees = []; preds = [f0]*len(X)
    for _ in range(n_trees):
        residuals = [y[i]-preds[i] for i in range(len(X))]
        t = Stump(); t.fit(X, residuals); trees.append(t)
        preds = [preds[i]+lr*t.predict(X[i]) for i in range(len(X))]
    return f0, trees, lr

def predict_gbr(model, x):
    f0, trees, lr = model
    return f0 + sum(lr*t.predict(x) for t in trees)

def main():
    if "--demo" in sys.argv:
        random.seed(42)
        X = [[i/10] for i in range(50)]
        y = [3*x[0]**2 - 2*x[0] + 1 + random.gauss(0,0.3) for x in X]
        model = gbr(X, y, n_trees=100, lr=0.1)
        preds = [predict_gbr(model, x) for x in X]
        mse = sum((p-t)**2 for p,t in zip(preds,y))/len(y)
        print(f"Gradient Boosting: 100 stumps, MSE: {mse:.4f}")
        for i in [0,12,25,37,49]:
            print(f"  x={X[i][0]:.1f} actual={y[i]:.2f} pred={preds[i]:.2f}")
    else:
        d=json.loads(sys.stdin.read())
        model=gbr(d["X"],d["y"],d.get("n_trees",50),d.get("lr",0.1))
        print(json.dumps([predict_gbr(model,x) for x in d.get("test",d["X"])]))
if __name__=="__main__": main()
