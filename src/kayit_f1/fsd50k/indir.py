"""sel.csv içindeki kayıtları FSD50K arşivinden tek tek indirir (curl gerekir).
Proje klasöründe:  python -m src.kayit_f1.fsd50k.indir"""
import subprocess,struct,zlib,csv,os,sys
from concurrent.futures import ThreadPoolExecutor as T
base="https://zenodo.org/records/4060432/files/FSD50K.%s_audio.%s?download=1"
def rng(u,a,b):
    for _ in range(8):
        r=subprocess.run(['curl','-sSL','-f','-m','120','-r',f'{a}-{b}' if b is not None else f'-{a}',u],capture_output=True)
        if r.returncode==0 and r.stdout: return r.stdout
    return b''
sel=list(csv.reader(open('src/kayit_f1/fsd50k/sel.csv')))
def idx(sp,nd):
    d=rng(base%(sp,'zip'),8_000_000,None); e=d.rfind(b'PK\x05\x06'); size,off=struct.unpack('<II',d[e+12:e+20]); 
    z=d.rfind(b'PK\x06\x06')
    if off==0xffffffff or size==0xffffffff: size=struct.unpack('<Q',d[z+40:z+48])[0]
    end=z if z>0 else e; c=d[end-size:end]; p=0; o={}
    while c[p:p+4]==b'PK\x01\x02':
        m,=struct.unpack('<H',c[p+10:p+12]); cs,us,nl,xl,cl,dk=struct.unpack('<IIHHHH',c[p+20:p+36]); of,=struct.unpack('<I',c[p+42:p+46]); n=c[p+46:p+46+nl].decode()
        o[os.path.basename(n)]=(m,cs,dk,of,nl); p+=46+nl+xl+cl
    return o
def get(a):
    sp,f,o=a; p=f'data/FSD50K/wav/{f}.wav'
    if os.path.exists(p): return 1
    m,cs,dk,of,nl=o[f+'.wav']; u=base%(sp,'zip' if dk==ND[sp] else f'z{dk+1:02d}'); b=rng(u,of,of+30+nl+200+cs)
    if b[:4]!=b'PK\x03\x04': return 0
    n,x=struct.unpack('<HH',b[26:30]); d=b[30+n+x:30+n+x+cs]
    if len(d)<cs: return 0
    try: open(p,'wb').write(zlib.decompress(d,-15) if m==8 else d); return 1
    except Exception: return 0
os.makedirs('data/FSD50K/wav',exist_ok=True)
ND={'dev':5,'eval':1}
I={s:idx(s,ND[s]) for s in ND}; print({s:len(v) for s,v in I.items()},flush=True)
J=[(s[0],s[1],I[s[0]]) for s in sorted(sel,key=lambda s:s[2]!='horn')]
with T(8) as t:
    k=0
    for i,r in enumerate(t.map(get,J)):
        k+=r
        if i%100==0: print(i,k,flush=True)
print('bitti',k,len(J))
