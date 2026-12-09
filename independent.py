"""Calculate the analyzer, electron bases and direct probability-level checks."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import differential_evolution

SIG = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
G = np.diag([0,0,1,1])
EYE = np.eye(2)


def mean():
    data = json.loads(Path(__file__).with_name('mean.json').read_text())
    rho = np.array(data['real'])+1j*np.array(data['imag'])
    return rho/rho.trace()


def parts(rho):
    return rho[:2,:2]+rho[2:,2:], rho[:2,2:]


def polar(rho):
    P, C = parts(rho)
    r = np.einsum('aij,ji->a',SIG,P).real
    t = np.trace(C)
    l = np.einsum('aij,ji->a',SIG,C)-t*r
    lam, axes = eigh(np.outer(l,l.conj()).real, np.eye(3)-np.outer(r,r))
    axis = axes[:,-1]
    axis = axis/np.linalg.norm(axis)
    if axis[0]<0:
        axis = -axis
    return 4*(abs(t)**2+lam[-1]),axis


def outcomes(rho, axis):
    P,C = parts(rho)
    pauli = np.einsum('a,aij->ij',axis,SIG)
    for sign in (1,-1):
        m = (EYE+sign*pauli)/2
        yield m, np.trace(m@P).real, np.trace(m@C)


def direct(rho,axis):
    return sum(4*abs(c)**2/p for _,p,c in outcomes(rho,axis))


def joint_qfi(rho):
    ev, V = np.linalg.eigh(rho)
    return 2*np.sum((ev[:,None]-ev)**2/(ev[:,None]+ev)*abs(V.conj().T@G@V)**2)


def main():
    rho = mean()
    p = np.trace(G@rho).real
    f,axis = polar(rho)
    print(f'FI per reconstructed link: electron {4*abs(np.trace(parts(rho)[1]))**2:.8f}, optical-first {f:.8f}, global joint {joint_qfi(rho):.8f}, coherent independent {4*p*(1-p):.8f}')
    print('Photon + analyzer (X,Y,Z):',' '.join(f'{a:.8f}' for a in axis))
    dp = -1j*(G@rho-rho@G)
    cf = 0
    for m, prob, c in outcomes(rho,axis):
        # If rho01 -> exp(+i phi)*c, the electron + vector is (1,exp(i alpha))/sqrt(2).
        alpha = np.pi/2-np.angle(c)
        ket = np.array([1,np.exp(1j*alpha)])/np.sqrt(2)
        proj = np.outer(ket,ket.conj())
        for e in (proj,EYE-proj):
            effect = np.kron(e,m)
            cf += np.trace(effect@dp).real**2/np.trace(effect@rho).real
        print(f'Polarization outcome probability {prob:.8f}; electron angle {np.rad2deg(alpha)%360:.5f} deg')
    assert abs(cf-f)<1e-12
    for eta,v in [(1.,1.),(.98,1.),(.98,.99),(.90,.98),(.80,.95)]:
        finfo = []
        for k in range(1,33):
            gain = np.diag([1,1,eta**(k/2),eta**(k/2)])
            filt = gain@rho@gain
            surv = np.trace(filt).real
            dose = p*sum(eta**j for j in range(k))
            finfo.append(k*k*v**(2*k)*surv*polar(filt/surv)[0]/dose/(4*eta))
        first = next((k for k,val in enumerate(finfo,1) if val>1), None)
        print(f'eta={eta:.2f} v={v:.2f}: first={first}, ratio at 1,4,8,16,32 = '+', '.join(f'{finfo[k-1]:.5f}' for k in (1,4,8,16,32)))
    def axis_from_angles(ab):
        a,b = ab
        return np.array([np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)])
    rng = np.random.default_rng(5430)
    for state in [rho]+[None]*20:
        if state is None:
            X = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
            state = X@X.conj().T
            state /= np.trace(state)
        res = differential_evolution(lambda angles:-direct(state,axis_from_angles(angles)),[(0,np.pi),(0,2*np.pi)],seed=67,tol=1e-10)
        value,ax = polar(state)
        assert abs(value+res.fun)<1e-8 and abs(direct(state,ax)-value)<1e-12
    print('Four-outcome probability FI and 21 numerical sphere optimizations passed.')


if __name__ == '__main__':
    main()
