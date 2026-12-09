"""Standard-library rational bounds on the polarization-assisted Fisher information."""
from fractions import Fraction as Q
import json
from pathlib import Path


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def load_state():
    raw = json.loads(Path(__file__).with_name('mean.json').read_text())
    norm = sum(raw['real'][j][j] for j in range(4))
    return [[[Q(v, norm) for v in row] for row in raw[key]] for key in ('real', 'imag')]


def bound(real, imag, transmission=Q(1), steps=72):
    # Square-root attenuation in the off-diagonal block is accounted for in the final factor.
    def marg(m, i, j):
        return m[i][j] + transmission*m[2+i][2+j]
    p = sum(real[j][j] for j in (2, 3))
    surv = 1-p+transmission*p
    r = [2*marg(real,0,1)/surv, -2*marg(imag,0,1)/surv,
         (marg(real,0,0)-marg(real,1,1))/surv]
    slack = 1-dot(r,r)
    assert slack > 0
    tr, ti = real[0][2]+real[1][3], imag[0][2]+imag[1][3]
    x = [real[0][3]+real[1][2], imag[1][2]-imag[0][3], real[0][2]-real[1][3]]
    y = [imag[0][3]+imag[1][2], real[0][3]-real[1][2], imag[0][2]-imag[1][3]]
    u = [a-tr*b for a,b in zip(x,r)]
    v = [a-ti*b for a,b in zip(y,r)]
    def metric(a,b):
        return dot(a,b)+dot(a,r)*dot(b,r)/slack
    a, d, b = metric(u,u), metric(v,v), metric(u,v)
    lower, upper = max(a,d), a+d
    for _ in range(steps):
        mid = (lower+upper)/2
        if (mid-a)*(mid-d) >= b*b:
            upper = mid
        else:
            lower = mid
    factor = 4*transmission/surv
    return factor*(tr*tr+ti*ti+lower), factor*(tr*tr+ti*ti+upper)


def main():
    state = load_state()
    sample = sum(state[0][j][j] for j in (2,3))
    lo, hi = bound(*state)
    floor = lo*10**10//1
    assert hi*10**10 < floor+1
    print(f'Certified 1-pass assisted FI in ({floor/10**10:.10f}, {(floor+1)/10**10:.10f})')
    print(f'Specimen-path population {float(sample):.10f}')
    for eta, v in [(Q(1),Q(1)),(Q(98,100),Q(1)),(Q(98,100),Q(99,100)),(Q(9,10),Q(98,100)),(Q(8,10),Q(95,100))]:
        visits = Q(0)
        first = None
        for k in range(1,61):
            visits += sample*eta**(k-1)
            lo,hi = bound(*state, eta**k, steps=50)
            factor = k*k*v**(2*k)/visits
            assert not (lo*factor <= 4*eta <= hi*factor)
            if lo*factor > 4*eta:
                first = k
                break
        if first is None:
            decay = eta*v*v
            assert Q(61*61)*decay**61 < eta and decay*Q(62,61)**2 < 1
        print(f'eta={float(eta):.2f}, v={float(v):.2f}: first pass count beating free-reference single-pass benchmark = {first}')
    print('Exact arithmetic and threshold checks passed.')


if __name__ == '__main__':
    main()
