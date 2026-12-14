import numpy as np
from scipy.linalg import lu_factor, lu_solve
import matplotlib.pyplot as plt


def cheb(N): #Gives Chebyshev nodes and differentiation matrix D
    
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))          # negative-sum trick: better round-off
    return D, x


def solve_pde(u0_fn, mu, N, dt, tf): #Solves using LU factorization for D after reducing D to 
                                     # (N-1) x (N-1). Solves for the function values at the 
                                     # Chebyshev nodes from the above function
    
    D, x = cheb(N)
    L = (D @ D)[1:-1, 1:-1]              # drop boundary rows/cols = make u(+-1)=0
    lu = lu_factor(np.eye(N - 1) - dt * L)   # factor once (O(N^3)). 
                                             # Same LU for all time steps. Only depends on N
    u = u0_fn(x)[1:-1]
    for _ in range(int(round(tf / dt))):
        u = lu_solve(lu, u + dt * mu * np.sin(u))   # O(N^2) per step
    out = np.zeros(N + 1)
    out[1:-1] = u
    return x, out


def bary_interp(xn, fn, xe):
    """Barycentric interpolation from Chebyshev nodes xn to arbitrary points xe."""
    w = (-1.0) ** np.arange(len(xn))
    w[0] *= 0.5
    w[-1] *= 0.5
    out = np.empty(len(xe))
    for i, xx in enumerate(xe):
        d = xx - xn
        k = np.where(d == 0)[0]
        if k.size != 0:
            out[i] = fn[k[0]]
        else:
            t = w / d
            out[i] = t @ fn / t.sum()
    return out


if __name__ == "__main__":
    u0 = lambda x: 0.5 * np.cos(np.pi * x / 2)
    mu, tf = 3.0, 1.0
    xe = np.linspace(-1, 1, 401)

    #Spatial Error convergence calculations
    dt = 1e-3
    xr, ur = solve_pde(u0, mu, 48, dt, tf)
    ref = bary_interp(xr, ur, xe)
    Ns = np.arange(5,50,5)
    errsp=[]
    us=[]
    xs=[]
    print("N   max error vs N=48 reference")
    for N in Ns:
        x, u = solve_pde(u0, mu, N, dt, tf)
        error = np.max(np.abs(bary_interp(x, u, xe) - ref))

        errsp.append(error)
        
        print(f"{N:3d} {error:.3e}")


        #PLot solution from chebyshev interpolation
        if N%5==0:
            plt.plot(x,u,label=f'N={N}')
    plt.legend()
    plt.grid(True)   
    plt.savefig('cheb_interpolation_space.pdf')     
    plt.show()


    #Spatial error convergence plots
        
    plt.loglog(Ns,errsp,marker='o',color='black')
    plt.grid(True)
    plt.savefig('cheb_spatial_error.pdf')
    plt.show()

    #Time convergence tests
    xr, ur = solve_pde(u0, mu, 24, 1.25e-4, tf)

    dts = np.arange(1e-3,1e-1,1e-2)
    errtm=[]
    ut=[]
    xt=[]
    
    print("dt   error   order")
    for dt in dts:
        x, u = solve_pde(u0, mu, 24, dt, tf)

        errtm.append(np.max(np.abs(u - ur)))

        o = "" if len(errtm) == 1 else f"{np.log2(errtm[-2] / errtm[-1]):.2f}"

        print(f"{dt:<6} {errtm[-1]:.3e} {o}")

        plt.plot(x,u,label=f'dt={dt}')

    plt.legend()
    plt.grid(True)
    plt.savefig('cheb_interpolation_time.pdf')        
    plt.show()

    plt.loglog(dts,errtm,marker='o',color='black')
    plt.gca().invert_xaxis()
    plt.grid(True)
    plt.savefig('cheb_time_error.pdf')
    plt.show()

