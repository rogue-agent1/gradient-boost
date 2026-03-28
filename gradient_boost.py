#!/usr/bin/env python3
"""gradient_boost - Gradient boosting with decision stumps."""
import sys, random
class Stump:
    def __init__(self): self.feature=0; self.threshold=0; self.left_val=0; self.right_val=0
    def predict(self, x): return self.left_val if x[self.feature]<=self.threshold else self.right_val
def fit_stump(X, residuals):
    best = Stump(); best_loss = float('inf')
    for f in range(len(X[0])):
        vals = sorted(set(row[f] for row in X))
        for v in vals:
            l = [residuals[i] for i in range(len(X)) if X[i][f]<=v]
            r = [residuals[i] for i in range(len(X)) if X[i][f]>v]
            if not l or not r: continue
            lm, rm = sum(l)/len(l), sum(r)/len(r)
            loss = sum((residuals[i]-lm)**2 for i in range(len(X)) if X[i][f]<=v) +                    sum((residuals[i]-rm)**2 for i in range(len(X)) if X[i][f]>v)
            if loss < best_loss:
                best_loss=loss; best.feature=f; best.threshold=v; best.left_val=lm; best.right_val=rm
    return best
def gradient_boost(X, Y, n_trees=50, lr=0.1):
    mean_y = sum(Y)/len(Y); stumps = []; predictions = [mean_y]*len(Y)
    for t in range(n_trees):
        residuals = [Y[i]-predictions[i] for i in range(len(Y))]
        stump = fit_stump(X, residuals); stumps.append(stump)
        for i in range(len(Y)): predictions[i] += lr * stump.predict(X[i])
        if t%10==0:
            mse = sum((Y[i]-predictions[i])**2 for i in range(len(Y)))/len(Y)
            print(f"Tree {t}: MSE={mse:.4f}")
    return mean_y, stumps, lr
if __name__=="__main__":
    random.seed(42)
    X = [[x] for x in [random.uniform(-5,5) for _ in range(100)]]
    Y = [x[0]**2 + random.gauss(0,1) for x in X]
    mean_y, stumps, lr = gradient_boost(X, Y)
    preds = [mean_y + lr*sum(s.predict(x) for s in stumps) for x in X]
    mse = sum((y-p)**2 for y,p in zip(Y,preds))/len(Y)
    print(f"Final MSE: {mse:.4f}")
