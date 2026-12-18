"""只接收指定的抖音作品链接或本地录像。不使用登录凭据、第三方解析站或播放流替代下载地址。"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlsplit, parse_qs
import json, math, re, secrets, time
import requests
import cv2

MAX_BYTES = 500*1024**2
ALLOWED = {'douyin.com','www.douyin.com','v.douyin.com','m.douyin.com','iesdouyin.com','www.iesdouyin.com','m.iesdouyin.com'}
CDN = ('douyinvod.com','douyin.com','iesdouyin.com','douyinpic.com','bytecdn.cn','byteimg.com','bytedance.com','douyinstatic.com','snssdk.com')
HINT = '抖音没有返回允许保存的视频。请在抖音中点「分享 → 保存本地」，再选择「上传本地视频」；若不能保存，请向作者索取获授权的原片。'
class ImportIssue(Exception):
    pass

def valid_url(url, media=False):
    try:
        p=urlsplit(url)
        host=p.hostname or ''
        ok=host in ALLOWED if not media else any(host==x or host.endswith('.'+x) for x in CDN)
        if not ok or p.scheme!='https' or p.port not in (None,443) or p.username is not None or p.password is not None or '\\' in url or re.search(r'[\x00-\x20\x7f]',url):
            raise ValueError
        return p
    except (ValueError,TypeError):
        raise ImportIssue('只支持抖音的单条视频作品链接，请重新复制。') from None

def numeric_id(p):
    match=re.fullmatch(r'/(?:share/)?video/([0-9]{10,23})/?',p.path)
    if match:return match[1]
    if p.hostname in ('douyin.com','www.douyin.com'):
        q=parse_qs(p.query)
        for key in ['modal_id','aweme_id']:
            item=q.get(key,[''])[0]
            if re.fullmatch(r'[0-9]{10,23}',item):return item
    return ''

def parse_share(text):
    if not text or not text.strip():raise ImportIssue('请先粘贴抖音链接或分享文案。')
    for s in re.findall(r'(?i)https?://[a-z0-9._~%:?#@!$&()*+,;=/\[\]\-]+',text[:4096]):
        try:
            p=valid_url(re.sub(r'^http://','https://',s.rstrip('.,!;)]'),flags=re.I))
        except ImportIssue:continue
        if p.hostname=='v.douyin.com' and re.fullmatch(r'/[A-Za-z0-9_\-]{3,64}/?',p.path):
            return 'https://v.douyin.com/'+p.path.strip('/')+'/'
        vid=numeric_id(p)
        if vid:return 'https://www.douyin.com/video/'+vid
    raise ImportIssue('没找到抖音作品链接。请在单条视频的「分享」里选择「复制链接」，不要用主页或直播间地址。')

def _open(client,url,*,media=False,resolve=False):
    for _ in range(5):
        p=valid_url(url,media)
        if resolve and numeric_id(p):return numeric_id(p)
        resp=client.get(url,stream=True,allow_redirects=False,timeout=(5,12))
        if resp.is_redirect:
            url=urljoin(url,resp.headers['Location'])
            resp.close()
            continue
        if resp.status_code!=200 or resolve:
            resp.close()
            raise ImportIssue(HINT if not resolve else '未能展开抖音短链接，请用作品长链接或上传本地视频。')
        return resp
    raise ImportIssue('抖音跳转次数过多，请重新复制作品链接。')

def chunks(resp,limit,seconds):
    if int(resp.headers.get('content-length','0') or 0)>limit:
        raise ImportIssue('文件太大，请上传不超过 500 MB 的片段。' if limit==MAX_BYTES else HINT)
    total=0; end=time.monotonic()+seconds
    for part in resp.iter_content(256*1024):
        total+=len(part)
        if total>limit or time.monotonic()>end:raise ImportIssue('读取超时或内容过大，请换短一些的视频或上传本地文件。')
        if part:yield part

def public_details(client,vid):
    # 公开分享页。只读 JSON，不运行网页中的任何脚本。
    with _open(client,'https://www.iesdouyin.com/share/video/'+vid+'/') as resp:
        html=b''.join(chunks(resp,5*1024**2,16)).decode('utf8','replace')
    match=re.search(r'(?:window\.)?_ROUTER_DATA\s*=\s*',html)
    if match:
        try:
            data=json.JSONDecoder().raw_decode(html[match.end():])[0]
            for page in data.get('loaderData',{}).values():
                if not isinstance(page,dict):continue
                for detail in (page.get('videoInfoRes') or {}).get('item_list',[]):
                    if str(detail.get('aweme_id',''))==vid:return detail
        except (KeyError,ValueError,AttributeError,TypeError):pass
    # 仅使用无需登录的公开作品信息。没有明确许可时拒绝导入。
    if '验证码' in html or '验证后继续' in html:raise ImportIssue(HINT)
    with _open(client,'https://www.douyin.com/aweme/v1/web/aweme/detail/?aweme_id='+vid) as resp:
        detail=json.loads(b''.join(chunks(resp,5*1024**2,16))).get('aweme_detail')
    if not isinstance(detail,dict) or str(detail.get('aweme_id',''))!=vid:raise ImportIssue(HINT)
    return detail

def download_url(detail):
    status=detail.get('status') or {}
    control=detail.get('video_control') or {}
    flags=[d.get('allow_download') for d in (control,status,detail) if 'allow_download' in d]
    if not flags or any(type(x) not in (int,bool) or x!=1 for x in flags) or status.get('is_delete') or status.get('is_prohibited') or status.get('private_status',0)!=0 or detail.get('is_private') or detail.get('is_drm') or detail.get("prevent_download") or control.get('prevent_download'):
        raise ImportIssue(HINT)
    for url in ((detail.get('video') or {}).get('download_addr') or {}).get('url_list',[]):
        if not isinstance(url,str):continue
        try:valid_url(url,True)
        except ImportIssue:continue
        return url
    raise ImportIssue(HINT)

def ingest(blocks,title,source,ext,link=''):
    if ext not in ('.mp4','.avi','.mkv','.mov','.m4v'):raise ImportIssue('请上传 MP4、MOV、M4V、AVI 或 MKV 格式的录像。')
    root=Path('runs')
    root.mkdir(exist_ok=True)
    if root.is_symlink() or root.resolve().parent!=Path.cwd().resolve():raise ImportIssue('请检查本机比赛目录。')
    out=root/(datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(4))
    out.mkdir()
    vid=out/('source'+ext)
    try:
        size=0; head=bytearray()
        with vid.open('xb') as f:
            for part in blocks:
                size+=len(part)
                if size>MAX_BYTES:raise ImportIssue('请选择 500 MB 以内的视频片段。')
                if len(head)<64:head.extend(part[:64-len(head)])
                f.write(part)
        if not (head[4:8] in (b'ftyp',b'moov',b'wide',b'mdat',b'free') or head[:4]==b'\x1aE\xdf\xa3' or (head[:4]==b'RIFF' and head[8:12]==b'AVI ')):
            raise ImportIssue('没有收到有效视频。请确认文件能够在本机播放，或重新保存为 MP4。')
        cap=cv2.VideoCapture(str(vid))
        try:
            ok,frame=cap.read()
            fps=float(cap.get(cv2.CAP_PROP_FPS))
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok or frame is None or not math.isfinite(fps) or fps<=0 or count<1:
                raise ImportIssue('读不到视频画面，请换一段可播放的 MP4。')
            h,w=frame.shape[:2]
        finally:cap.release()
        label=re.sub(r'[^\w\u3400-\u9fff ，。、·—-]','',str(title))[:48].strip() or '比赛录像'
        meta=dict(title=label,source=source,link=link,file=vid.name,width=w,height=h,fps=fps,frames=count,size=size)
        (out/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        return out.as_posix(),meta
    except BaseException:
        for path in (vid,out/'meta.json'):path.unlink(missing_ok=True)
        out.rmdir()
        raise

def from_douyin(text):
    url=parse_share(text)
    try:
        with requests.Session() as client:
            client.trust_env=False
            vid=_open(client,url,resolve=True)
            detail=public_details(client,vid)
            addr=download_url(detail)
            with _open(client,addr,media=True) as resp:
                return ingest(chunks(resp,MAX_BYTES,120),detail.get('desc') or '抖音视频 '+vid,'抖音分享','.mp4','https://www.douyin.com/video/'+vid)
    except requests.RequestException:
        raise ImportIssue('暂时无法连接抖音。请检查网络后重试，或上传已保存的视频。') from None
    except (TypeError,ValueError,AttributeError,KeyError):
        raise ImportIssue(HINT) from None

def from_file(upload):
    upload.seek(0)
    return ingest(iter(lambda:upload.read(1024*1024),b''),Path(upload.name).stem,'本地上传',Path(upload.name).suffix.lower())
