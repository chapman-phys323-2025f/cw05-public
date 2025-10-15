import numpy as np

class Domain:
    def __init__(self,bounds,n):
        self.bounds = bounds
        xmin, xmax = bounds
        self.n = n
        self.x = np.linspace(xmin,xmax,n) 
        self.dx = self.x[1] - self.x[0] #distance between any two points is the same when using linspace
        self.D = None
        self.fs = {}

    def sample(self,f,label=None): 
        f_approx = f(self.x)
        if label is not None:
            self.fs[label] = (f_approx, f)
        return (f_approx, f)


    def gradient(self, regen=False):

        if self.D is not None and not regen: 
            return self.D

        D = np.zeros((self.n,self.n))
        D += np.diag(np.ones(self.n-1), 1)
        D -= np.diag(np.ones(self.n-1), -1)
        D /= (2*self.dx)
        #then, it is necessary to explicitly define the corners since they have an issue with the boundary conditions.
        D[0,0] = -1/self.dx
        D[0,1] = 1/self.dx
        D[-1,-2] = -1/self.dx
        D[-1,-1] = 1/self.dx
        self.D = D
        return self.D

    def resample(self, n):
        self.n = n
        xmin,xmax = self.bounds
        self.x = np.linspace(xmin,xmax,n)
        self.dx = self.x[1] - self.x[0]
    
        self.gradient(regen = True)

        for label, (_,f) in self.fs.items():
            f_approx = f(self.x)
            self.fs[label] = (f_approx, f)



