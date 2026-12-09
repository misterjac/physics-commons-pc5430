"""Reanalyze the Henke et al. source archive in its two reported polarization bases."""
import argparse
import hashlib
import io
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import loadmat
from independent import mean, polar, outcomes, SIG


def batches(dataset):
    for start in range(100000,1000000,12000):
        raw = dataset[0,start:min(start+12000,1000000)]
        yield (raw['real']+1j*raw['imag']).swapaxes(-1,-2)


def evaluate(chain):
    with h5py.File(chain) as h:
        ds = h['rec_rho']
        assert ds.shape == (6,1000000,4,4)
        avg = sum(block.sum(axis=0) for block in batches(ds))/900000
        best, axis = polar(avg)
        print(f'First retained-chain mean FI {best:.8f}; analyzer X,Y,Z in chain basis', ' '.join(f'{a:.8f}' for a in axis))
        effects = [(m,np.exp(1j*(np.pi/2-np.angle(c)))) for m,_,c in outcomes(avg,axis)]
        values = []
        for rho in batches(ds):
            P = rho[:,:2,:2]+rho[:,2:,2:]
            C = rho[:,:2,2:]
            r = np.einsum('aij,nji->na',SIG,P).real
            t = C.trace(axis1=1,axis2=2)
            l = np.einsum('aij,nji->na',SIG,C)-t[:,None]*r
            u,v = l.real,l.imag
            def metric(a,b):
                return (a*b).sum(1)+(a*r).sum(1)*(b*r).sum(1)/(1-(r*r).sum(1))
            a,d,b = metric(u,u),metric(v,v),metric(u,v)
            f = 4*(abs(t)**2+(a+d+np.hypot(a-d,2*b))/2)
            p = rho[:,2:,2:].trace(axis1=1,axis2=2).real
            fixed = np.zeros(len(rho))
            for m,phase in effects:
                prob = np.einsum('ij,nji->n',m,P).real
                z = phase*np.einsum('ij,nji->n',m,C)
                fixed += 4*prob*z.imag**2/(prob**2-4*z.real**2)
            assert np.all(fixed<=f+2e-13)
            values.append(np.column_stack((4*abs(t)**2,f,fixed,4*p*(1-p),np.floor(4*p/fixed)+1)))
    data = np.concatenate(values)
    for col,name in enumerate(('electron only','optimal per draw','frozen physical settings','coherent independent at same p','lossless first k for frozen settings')):
        print(name, '2.5%, median, 97.5%:', ' '.join(f'{a:.7f}' for a in np.quantile(data[:,col],[.025,.5,.975])))
    print('Retained entries:',len(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('zip',type=Path)
    parser.add_argument('--extracted-chain',type=Path)
    args = parser.parse_args()
    with args.zip.open('rb') as f:
        assert hashlib.file_digest(f,'md5').hexdigest()=='92610782b5675ac89394f941f199ff03'
    with ZipFile(args.zip) as z:
        mat = z.read('Data/Figure4a_rho_avg.mat')
        assert hashlib.sha256(mat).hexdigest()=='63169c565eb43830c261c6ea7744cfe788f4dddf012183e51e2dcd700be8c617'
        rho = loadmat(io.BytesIO(mat))['rho']
        assert np.max(abs(rho-mean()))<1e-13
        print(f'Full-precision display mean FI {polar(rho)[0]:.8f}')
        with tempfile.TemporaryDirectory() as tmp:
            path = args.extracted_chain or Path(tmp)/'chain.mat'
            if args.extracted_chain is None:
                with z.open('Data/Figure4_Bayesian_rec_chain.mat') as src, path.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
            else:
                import zlib
                crc = 0
                with path.open('rb') as src:
                    for part in iter(lambda:src.read(1024*1024),b''):
                        crc = zlib.crc32(part,crc)
                assert crc == z.getinfo('Data/Figure4_Bayesian_rec_chain.mat').CRC
            evaluate(path)


if __name__ == '__main__':
    main()
