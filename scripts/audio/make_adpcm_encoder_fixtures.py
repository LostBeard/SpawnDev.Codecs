"""AdpcmEncoderGpu's rules in Python, and what they give: TestData/SoundEnc/adpcm.tsv.

    py -3.13 scripts/audio/make_adpcm_encoder_fixtures.py [write|check]

Each line: kind (0 Microsoft's, 1 IMA's in WAV, 2 IMA's in Apple's packets), bits, channels, bytes of a block, ways the search follows, bytes of the data, their SHA-256.
The sound is made by sound() below and by the test in the same way, in integers. Every file with one or two channels is decoded by ffmpeg, whose samples have to be the ones that the search foresaw; its encoder's
signal to noise ratio is shown beside ours. Needs numpy and numba. Nothing in here comes from another encoder: the formats are described in AdpcmDecoderGpu.cs.
"""
import hashlib, os, struct, subprocess, sys, tempfile
import numpy as np, numba as nb

STEPS = np.array([7,8,9,10,11,12,13,14,16,17,19,21,23,25,28,31,34,37,41,45,50,55,60,66,73,80,88,97,107,118,130,143,157,173,190,209,230,253,279,307,337,371,408,449,494,544,598,658,724,796,876,963,1060,1166,1282,1411,1552,1707,1878,2066,2272,2499,2749,3024,3327,3660,4026,4428,4871,5358,5894,6484,7132,7845,8630,9493,10442,11487,12635,13899,15289,16818,18500,20350,22385,24623,27086,29794,32767], np.int64)
FACT = np.array([230, 230, 230, 230, 307, 409, 512, 614, 768], np.int64)
PAIRS = np.array([[256, 0], [512, -256], [0, 0], [192, 64], [240, 0], [460, -208], [392, -232]], np.int64)
CAP = 0x3FFFFFFF
@nb.njit
def lim(v): return max(-32768,min(32767,v))
@nb.njit
def tdiv(a,b): return a//b if a>=0 else -((-a)//b)
@nb.njit
def step_of(kind,bits,raw,s1,pr,st):
    """the sample and the step (or its number) behind a code"""
    if kind==0:
        c=raw-16 if raw>=8 else raw
        return lim(pr+c*st), max(16,min(2147483647//768,(FACT[abs(c)]*st)>>8))
    q=STEPS[st]; d=q>>(bits-1)
    for k in range(bits-1):
        if (raw>>(bits-2-k))&1: d+=q>>k
    half=1<<(bits-2); size=raw&(2*half-1)
    ch=-1 if size<half else (size-half+1)*(2 if bits==4 else 1)
    return lim(s1-d if (raw>>(bits-1))&1 else s1+d), max(0,min(88,st+ch))
@nb.njit
def near(kind,bits,d,st,k):
    """the k-th candidate of -1, 0, 1 around the nearest code"""
    a=abs(d)
    if kind==0:
        q=(a+(st>>1))//st; q=-q if d<0 else q
        return max(-8,min(7,q+k))&15
    most=(1<<(bits-1))-1; m=min(most,a*((most+1)>>1)//STEPS[st])+k
    neg=(d<0)!=(m<0); m=max(0,min(most,m))
    return m|(int(neg)<<(bits-1))
@nb.njit
def pred(kind,s1,s2,a,b): return tdiv(s1*a+s2*b,256) if kind==0 else s1
@nb.njit
def greedy(kind,bits,x,at,n,s1,s2,st,a,b):
    tot=0
    for i in range(n):
        p=pred(kind,s1,s2,a,b); raw=near(kind,bits,x[at+i]-p,st,0); v,ns=step_of(kind,bits,raw,s1,p,st)
        tot+=(x[at+i]-v)**2; s2=s1; s1=v; st=ns
    return tot
@nb.njit
def choose(kind,bits,x,at,n):
    """a unit's start: pair, step, second and first sample (Microsoft); 0, step's number, 0, sample (IMA)"""
    best=1<<62; r=(0,0,0,0)
    if kind==0:
        for p in range(7):
            a,b=PAIRS[p]; mean=0
            h=min(n-2,16)
            for i in range(h): mean+=abs(x[at+2+i]-tdiv(x[at+1+i]*a+x[at+i]*b,256))
            mean//=h
            for k in range(4):
                st=max(16,min(32767,2*mean>>k)); e=greedy(0,4,x,at+2,n-2,x[at+1],x[at],st,a,b)
                if e<best: best=e; r=(p,st,x[at+1],x[at])
        return r
    mean=0
    for i in range(8): mean+=abs(x[at+1+i]-x[at+i])
    mean>>=3; i0=0
    for k in range(88): i0+=1 if STEPS[k]<mean else 0
    s=x[at] if kind==1 else max(-32768,min(32640,(x[at]+64)>>7<<7))
    for k in range(8):
        ix=max(0,min(88,i0+(k-4)*3)); e=greedy(1,bits,x,at+(1 if kind==1 else 0),min(n-1,256) if kind==1 else 64,s,0,ix,0,0)
        if e<best: best=e; r=(0,ix,0,s)
    return r
@nb.njit
def search(kind,bits,x,at,n,s1,s2,st,a,b,K,avoidS,avoidI,codes,heads,rec):
    S1=np.zeros(K,np.int64);S2=np.zeros(K,np.int64);ST=np.zeros(K,np.int64);E=np.zeros(K,np.int64)
    N1=np.zeros(K,np.int64);N2=np.zeros(K,np.int64);NT=np.zeros(K,np.int64);NE=np.zeros(K,np.int64);NW=np.zeros(K,np.int64)
    way=np.zeros((64,K),np.int64)
    S1[0]=s1;S2[0]=s2;ST[0]=st;cnt=1
    for i in range(n):
        if i&63==0: heads[i>>6]=((S1[0]&0xFF80)|ST[0]) if kind==2 else 0
        t=x[at+i]; nc=0; last=(kind==2) and i==n-1 and avoidI>=0
        for j in range(cnt):
            p=pred(kind,S1[j],S2[j],a,b)
            for k in range(16 if last else 3):
                raw=k if last else near(kind,bits,t-p,ST[j],1-k)   # the larger first: where samples are cut off at full scale, it leaves the larger step
                v,ns=step_of(kind,bits,raw,S1[j],p,ST[j]); d=min(abs(t-v),32767); e=E[j]+d*d; o2=S1[j] if kind==0 else 0
                dup=-1
                for m in range(nc):
                    if N1[m]==v and NT[m]==ns and N2[m]==o2: dup=m
                if last and ns==avoidI and abs(v-avoidS)<128: ok=False
                elif dup>=0: ok=e<NE[dup]
                else: ok=nc<K or e<NE[nc-1]
                if ok:
                    if dup>=0: q=dup
                    else:
                        if nc<K: nc+=1
                        q=nc-1
                    while q>0 and NE[q-1]>e:
                        N1[q]=N1[q-1];N2[q]=N2[q-1];NT[q]=NT[q-1];NE[q]=NE[q-1];NW[q]=NW[q-1];q-=1
                    N1[q]=v;N2[q]=o2;NT[q]=ns;NE[q]=e;NW[q]=j<<4|raw
        base=NE[0];cnt=nc;w=i&63
        for m in range(nc): S1[m]=N1[m];S2[m]=N2[m];ST[m]=NT[m];E[m]=min(NE[m]-base,CAP);way[w,m]=NW[m]
        if w==63 or i==n-1:
            m=0
            for z in range(w,-1,-1): codes[i-w+z]=way[z,m]&15; m=way[z,m]>>4
            cnt=1
    # what a decoder makes of it
    for i in range(n):
        p=pred(kind,s1,s2,a,b); v,ns=step_of(kind,bits,codes[i],s1,p,st); rec[at+i]=v; s2=s1;s1=v;st=ns
SEG=64
def encode(x,channels,kind,bits=4,block=1024,K=8):
    """x: int16 frames, channels -> the data's bytes and the samples decoders give"""
    x=x.astype(np.int64); f=len(x); C=channels
    if kind==2: each=64; size=34*C
    elif kind==0: each=2+(block-7*C)*2//C; size=block
    else: each=1+(block-4*C)//((12 if bits==3 else 4)*C)*(32 if bits==3 else 8); size=block
    blocks=-(-f//each); x=np.concatenate([x,np.repeat(x[-1:],blocks*each-f,0)]); rec=np.zeros_like(x); out=bytearray(blocks*size)
    per=SEG if kind==2 else 1; units=-(-blocks//per)
    for c in range(C):
        ch=np.ascontiguousarray(x[:,c]); r=np.zeros_like(ch); starts=[choose(kind,bits,ch,u*per*each,min(per,blocks-u*per)*each) for u in range(units)]
        for u in range(units):
            at=u*per*each; n=min(per,blocks-u*per)*each; p,st,b1,b0=starts[u]; skip=2 if kind==0 else 1 if kind==1 else 0
            codes=np.zeros(n+8,np.int64); heads=np.zeros(n//64+2,np.int64); av=starts[u+1] if kind==2 and u+1<units else (0,-1,0,0)
            r[at:at+skip]=ch[at:at+skip]
            if kind==0: search(0,4,ch,at+2,n-2,b1,b0,st,PAIRS[p,0],PAIRS[p,1],K,0,-1,codes,heads,r)
            else: search(kind,bits,ch,at+skip,n-skip,b0,0,st,0,0,K,av[3],av[1],codes,heads,r)
            if kind==0:
                o=u*size; out[o+c]=p; out[o+C+2*c:o+C+2*c+2]=struct.pack("<h",st); out[o+3*C+2*c:o+3*C+2*c+2]=struct.pack("<h",b1); out[o+5*C+2*c:o+5*C+2*c+2]=struct.pack("<h",b0)
                for i in range(n-2): k=i*C+c; out[o+7*C+(k>>1)]|=int(codes[i])<<(0 if k&1 else 4)
            elif kind==1:
                o=u*size; out[o+4*c:o+4*c+4]=struct.pack("<hBB",b0,st,0); turn,words=(32,3) if bits==3 else (8,1)
                for i in range(n-1):
                    g=i//turn; bit=(i-g*turn)*bits
                    for z in range(bits):
                        if codes[i]>>z&1: bb=bit+z; y=bb>>3; out[o+4*C+4*c+4*C*words*g+(y>>2)*4*C+(y&3)]|=1<<(bb&7)
            else:
                for q in range(n//64):
                    o=(u*SEG+q)*size+34*c; out[o:o+2]=struct.pack(">H",int(heads[q])&0xFFFF)
                    for i in range(64): out[o+2+(i>>1)]|=int(codes[q*64+i])<<((i&1)*4)
        rec[:,c]=r
    return bytes(out),rec,each
def wav(data,kind,bits,block,each,rate,C,frames):
    if kind==0: fmt=struct.pack("<HHIIHHHHH",2,C,rate,rate*block//each,block,4,32,each,7)+PAIRS.astype("<i2").tobytes()
    else: fmt=struct.pack("<HHIIHHHH",0x11,C,rate,rate*block//each,block,bits,2,each)
    body=b"WAVEfmt "+struct.pack("<I",len(fmt))+fmt+b"fact"+struct.pack("<II",4,frames)+b"data"+struct.pack("<I",len(data))+data+b"\0"*(len(data)&1)
    return b"RIFF"+struct.pack("<I",len(body))+body
def caf(data,rate,C,frames):
    blocks=len(data)//(34*C)
    return b"caff\0\1\0\0desc"+struct.pack(">Qd4sIIIII",32,rate,b"ima4",0,34*C,64,C,0)+b"pakt"+struct.pack(">QqqII",24,blocks,frames,0,blocks*64-frames)+b"data"+struct.pack(">QI",len(data)+4,0)+data

def sound(frames, channels):
    """interleaved 16 bits: a tone that rises, noise at full scale, next to nothing, edges, a quiet tone with some noise"""
    x = np.zeros((frames, channels), np.int64); state = 12345; phase = [0] * channels
    for i in range(frames):
        for c in range(channels):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            r = (state >> 16) - 32768
            phase[c] = (phase[c] + 331 + 97 * c + (i >> 3)) & 0xFFFF
            tone = abs(phase[c] - 32768) - 16384
            part = i // 2500 % 5
            x[i, c] = (tone * 7 >> 2) + (r >> 7) if part == 0 else r if part == 1 else 57 + (r & 3) if part == 2 else (32767 if (i // 37 + c) & 1 else -32768) if part == 3 else (tone >> 4) + (r >> 10)
    return np.clip(x, -32768, 32767)
def snr(x, r): return 10 * np.log10((x.astype(float) ** 2).sum() / max(((x - r).astype(float) ** 2).sum(), 1e-9))
def ffmpeg(args, data=b""): return subprocess.run(["ffmpeg", "-v", "error", "-y", *args], input=data, capture_output=True, check=True).stdout
def play(name, channels): return np.frombuffer(ffmpeg(["-i", name, "-f", "s16le", "-"]), "<i2").astype(np.int64).reshape(-1, channels)
if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "SoundEnc", "adpcm.tsv")
    rows, theirs = [], {}
    frames = 12700
    cases = [(0, 4, c, b, k) for c in (1, 2) for b, k in ((1024, 8), (1024, 1), (2048, 3), (33 if c == 1 else 35, 16), (256, 5))]
    cases += [(1, 4, c, b, k) for c in (1, 2) for b, k in ((1024, 8), (1024, 1), (2048, 2), (32, 16), (256, 5))]
    cases += [(1, 3, c, 4 * c + 12 * c * n, k) for c in (1, 2) for n, k in ((42, 8), (3, 1), (3 if c == 1 else 2, 16))]
    cases += [(2, 4, c, 34 * c, k) for c in (1, 2, 3, 6) for k in ((8, 1, 16) if c < 3 else (4,))]
    with tempfile.TemporaryDirectory() as d:
        for kind, bits, channels, block, ways in cases:
            x = sound(frames, channels)
            data, rec, each = encode(x, channels, kind, bits, block, ways)
            f = os.path.join(d, "x." + ("caf" if kind == 2 else "wav"))
            open(f, "wb").write(caf(data, 44100, channels, frames) if kind == 2 else wav(data, kind, bits, block, each, 44100, channels, frames))
            if channels < 3:    # ffmpeg plays Apple's packets with one or two channels
                got = play(f, channels)
                assert len(got) >= frames and (got[:frames] == rec[:frames]).all(), (kind, bits, channels, block, ways, "ffmpeg hears something else")
            if (kind, channels) not in theirs and bits == 4 and channels < 3:
                ffmpeg(["-f", "s16le", "-ar", "44100", "-ac", str(channels), "-i", "-", "-c:a", ("adpcm_ms", "adpcm_ima_wav", "adpcm_ima_qt")[kind], f], x.astype("<i2").tobytes())
                r = play(f, channels)[:frames]; theirs[kind, channels] = snr(x[:len(r)], r)
            rows.append((kind, bits, channels, block, ways, len(data), hashlib.sha256(data).hexdigest()))
            print(*rows[-1][:6], f"{snr(x, rec[:frames]):.2f} dB", f"(ffmpeg's encoder {theirs[kind, channels]:.2f})" if bits == 4 and channels < 3 else "")
    text = "".join("\t".join(map(str, r)) + "\n" for r in rows)
    if sys.argv[1:] == ["write"]: open(path, "w", newline="\n").write(text)
    else: print("same as the file:", open(path, newline="").read().replace("\r", "") == text)
