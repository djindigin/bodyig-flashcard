"""Local flashcard authoring server. No writes to the learning site."""
import base64, hashlib, io, json, os, re, secrets, subprocess, sys, tempfile
import urllib.request, urllib.error, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "vendor"))
import pyewts
ewts = pyewts.pyewts()
RATE = 24000
TOKEN = secrets.token_urlsafe()
PROMPT = """识别藏汉单词表。按每对藏汉列从上到下，再从左向右，保持原顺序和重复项。
每格所有动词词形合为一条，用空格隔开，保留藏文标点。不要补写或纠正。仅输出 JSON 对象
{"cards":[{"tibetan":"藏文","meaning":"中文","pos":"如 v.，无则空串","forms":1}]}。
forms 是格内词形数量，普通词填1。"""

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def wylie(t):
    return ', '.join(ewts.toWylie(part.strip()).strip().rstrip('/ ')
                     for part in re.split(r'(?<=།)\s*|\s+', t) if part.strip())

def recognize(d):
    url = os.getenv('CARD_VISION_URL','https://api.openai.com/v1/chat/completions')
    key = d.get('key') or os.getenv('OPENAI_API_KEY')
    check(key or url.startswith('http://127.0.0.1:'), '请填写密钥，或粘贴识别结果')
    check(url.startswith(('https://','http://127.0.0.1:')), '仅支持 HTTPS 或本机服务')
    check(re.fullmatch(r'data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+',d['image']), '请选择 JPG、PNG 或 WebP')
    data = dict(model=d['model'],messages=[dict(role='user',content=[
        dict(type='text',text=PROMPT),dict(type='image_url',image_url=dict(url=d['image']))])])
    req = urllib.request.Request(url,json.dumps(data).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+(key or '')})
    try:
        with urllib.request.urlopen(req,timeout=150) as r:
            s = json.load(r)['choices'][0]['message']['content']
        return json.loads(s[s.index('{'):s.rindex('}')+1])['cards']
    except urllib.error.HTTPError as e:
        raise ValueError(f'识别服务 HTTP {e.code}，请检查模型、密钥和额度') from e

def ff(args, data=None):
    p = subprocess.run(['ffmpeg','-nostdin','-v','error',*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
    check(p.returncode==0 and p.stdout,'音频解码或编码失败，请检查 FFmpeg 和文件格式')
    return p.stdout

def decode(blob):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'input'
        path.write_bytes(blob)
        return ff(['-protocol_whitelist','file','-format_whitelist','mov,mp4,m4a,3gp,3g2,mj2,mp3,wav,flac,ogg,aac,matroska,webm',
                   '-i',str(path),'-t','1801','-ac','1','-ar',str(RATE),'-f','s16le','-'])

def detect(pcm,gap,db):
    x = np.frombuffer(pcm,dtype='<i2').astype('f')
    n = RATE//100
    check(len(x)>=n and len(x)<=1800*RATE,'音频须在 0.01 秒至 30 分钟之间')
    energy = np.sqrt(np.mean(x[:len(x)//n*n].reshape(-1,n)**2,axis=1))
    threshold = max(8,np.sqrt(np.mean(energy**2))*10**(db/20))
    spans=[]
    for i in np.flatnonzero(energy>threshold).tolist():
        if spans and i-spans[-1][1]<gap/10:
            spans[-1][1]=i+1
        else:
            spans.append([i,i+1])
    spans=[(a/100,b/100) for a,b in spans if b-a>=.07*100]
    check(spans,'未检测到语音，请降低门限')
    return spans

def align(rows,spans,duration):
    # Partition in order. Prefer a longer break after Chinese, similar repeated
    # utterances and enough room for all inflections. Allow merges and splits.
    m=len(spans)
    check(0<len(rows)<=500 and m<=5000,'请导入 1–500 条，片段过多时请增大静音间隔')
    dp={0:(0,None)}
    for row in rows:
        k=max(1,min(10,int(row.get('forms') or row['tibetan'].count('།') or 1)))
        expected=3 if k==1 else k+1
        nxt={}
        for a,(cost,path) in dp.items():
            for b in range(a+max(1,expected-2),min(m,a+expected+4)+1):
                pause=spans[b][0]-spans[b-1][1] if b<m else 1
                score=cost+abs(b-a-expected)*.86-2.8*min(1.25,pause)
                if k==1 and b-a>=3:
                    score+=min(1,abs((spans[a][1]-spans[a][0])-(spans[a+1][1]-spans[a+1][0]))*2)
                if b not in nxt or score<nxt[b][0]:
                    nxt[b]=(score,(path,a,b,k,expected))
        dp=nxt
    check(m in dp,f'检测到 {m} 段，无法对齐。请核对行数、词形数或调整静音间隔')
    path=dp[m][1]
    for row in reversed(rows):
        path,a,b,k,expected=path
        row['start']=round(max(0,spans[a][0]-.12),3)
        row['end']=round(min(duration,spans[min(a+k,b)-1][1]+.12),3)
        row['note']='片段数异常' if b-a!=expected else ('多词形' if k>1 else '')
        row['forms']=k
        row['wylie']=row.get('wylie') or wylie(row['tibetan'])
    return rows

def package(name,rows,pcm,root=ROOT):
    check(re.fullmatch(r'[\w（）()\-]{1,55}',name),'课名限文字、数字、括号、下划线和短横线')
    check(0<len(rows)<=500,'词条数量无效')
    book=json.loads((root/'words.json').read_text('utf-8-sig'))
    old=book['cards']
    check(not any(c.get('source')==name for c in old),'已有同名课程，请更换课名')
    used={s.strip().casefold() for c in old for s in str(c.get('id','')).split(',')}
    end=0
    jobs=[]
    for i,row in enumerate(rows,1):
        aid=f'{name}_{i:03}'
        check(aid.casefold() not in used and not (root/'clips'/f'{aid}.mp3').exists(),f'{aid} 已存在')
        card={f:str(row.get(f,'') or '').strip() for f in ('tibetan','meaning','pos','wylie','pronunciation','example')}
        check(card['tibetan'] and card['meaning'] and not any(re.search('[<>]',v) for v in card.values()),f'第 {i} 条文字缺失或包含尖括号')
        a,b=[round(float(row[f])*RATE) for f in ('start','end')]
        check(end<=a<b<=len(pcm)//2 and b-a>=RATE*.05,f'第 {i} 条时间越界、过短或重叠')
        end=b
        card.update(id=aid,source=name)
        card['wylie']=card['wylie'] or wylie(card['tibetan'])
        old.append(card)
        jobs.append((aid,a,b))
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for aid,a,b in jobs:
            mp3=ff(['-f','s16le','-ar',str(RATE),'-ac','1','-i','pipe:0','-b:a','96k','-f','mp3','pipe:1'],pcm[a*2:b*2])
            z.writestr(f'clips/{aid}.mp3',mp3)
        z.writestr('words.json',json.dumps(book,ensure_ascii=False,indent=2).encode())
    return out.getvalue()

class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json',status=200):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host')!=self.server.address or self.path!='/':
            return self.send_error(404)
        html=(HERE/'ui.html').read_text('utf8').replace('__TOKEN__',TOKEN)
        self.reply(html.encode(),'text/html;charset=utf-8')

    def do_POST(self):
        s=self.server
        if self.headers.get('X-Token')!=TOKEN or self.headers.get('Host')!=s.address:
            return self.send_error(403)
        try:
            size=int(self.headers['Content-Length'])
            check(0<size<=150*1024**2,'请使用小于 150 MB 的文件')
            body=self.rfile.read(size)
            if self.path=='/audio':
                pcm=decode(body)
                check(len(pcm)<=1800*RATE*2,'最长支持 30 分钟')
                digest=hashlib.sha256(body).hexdigest()
                s.record=(digest,pcm)
                return self.reply(dict(hash=digest,duration=len(pcm)/2/RATE))
            d=json.loads(body)
            if self.path=='/sample-audio':
                path=ROOT.parent/'就医（1）单词.m4a'
                check(path.is_file() and path.stat().st_size==3407658,'请手动选择示例录音')
                data=path.read_bytes()
                check(hashlib.sha256(data).hexdigest()=='439f9361f597864107acbacc8057b3b443fb9e285623ac951f184223af8a1bb2','请手动选择示例录音')
                return self.reply(data,'audio/mp4')
            if self.path=='/config':
                return self.reply(dict(prompt=PROMPT,url=os.getenv('CARD_VISION_URL','https://api.openai.com/v1/chat/completions'),sample=json.loads((HERE/'sample.json').read_text('utf8'))))
            if self.path=='/ocr':
                return self.reply(recognize(d))
            if self.path=='/wylie':
                return self.reply(wylie(d['text']))
            digest,pcm=getattr(s,'record',(None,None))
            check(d.get('hash')==digest and d.get('hash'),'请重新选择对应的音频')
            if self.path=='/align':
                spans=detect(pcm,float(d['gap']),float(d['db']))
                return self.reply(dict(count=len(spans),rows=align(d['rows'],spans,len(pcm)/2/RATE)))
            if self.path=='/export':
                return self.reply(package(d['name'],d['rows'],pcm),'application/zip')
            self.send_error(404)
        except Exception as e:
            self.reply(dict(error=str(e) or '处理失败'),status=400)

if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        server.address='127.0.0.1:'+str(server.server_port)
        url='http://'+server.address+'/'
        print(url,flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        server.serve_forever()


