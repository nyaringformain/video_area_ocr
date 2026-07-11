import os, json, time, gzip, uuid, requests
from typing import Any, Dict, Iterable, List, Tuple, Optional

API_BASE = "https://api.chzzk.naver.com/service/v1/videos/{vid}/chats"

HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "User-Agent": "Mozilla/5.0",
    # 안정성 향상을 원하면 주석 해제
    # "Origin": "https://chzzk.naver.com",
    # "Referer": "https://chzzk.naver.com/video/{vid}",
    # "DeviceId": uuid.uuid4().hex,  # 세션 고정 UUID 권장
}

# -------------- HTTP & IO --------------

def _get_json(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    delay = 0.25
    for _ in range(7):
        r = requests.get(url, params=params, headers=HEADERS, timeout=20)
        if r.status_code == 400 and params.get("previousVideoChatSize") != 50:
            raise RuntimeError("previousVideoChatSize는 50만 허용됩니다.")
        if r.status_code == 429:
            sleep_for = float(r.headers.get("Retry-After") or delay)
            time.sleep(sleep_for); delay = min(delay * 2, 8.0); continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("연속된 네트워크/레이트리밋 오류")

def _save_minimal_chunk(path: str, cursor: int, content: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    minimal = {"playerMessageTime": int(cursor), "content": content}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(minimal, f, ensure_ascii=False)

def _load_gz_json(path: str) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

# -------------- 크롤링 --------------

def crawl_all_minimal(video_id: str, outdir: str = "raw") -> List[str]:
    """모든 구간을 minimal 구조로 저장하고 파일 경로를 반환."""
    base = API_BASE.format(vid=video_id)
    raw_dir = os.path.join(outdir, video_id)
    os.makedirs(raw_dir, exist_ok=True)

    existing = {
        int(fn.split("_", 1)[1].split(".json")[0])
        for fn in os.listdir(raw_dir)
        if fn.startswith("t_") and fn.endswith(".json.gz")
        and fn.split("_", 1)[1].split(".json")[0].isdigit()
    }

    t = 0
    paths: List[str] = []
    seen = set(existing)

    while True:
        path = os.path.join(raw_dir, f"t_{t}.json.gz")
        if t in seen:
            data = _load_gz_json(path)
            content = (data or {}).get("content") or {}
        else:
            params = {"playerMessageTime": t, "previousVideoChatSize": 50}
            data = _get_json(base, params)
            content = (data or {}).get("content") or {}
            _save_minimal_chunk(path, t, content)

        paths.append(path)
        nxt = content.get("nextPlayerMessageTime")
        video = content.get("videoChats") or []

        if nxt is None or not video or int(nxt) <= int(t):
            break

        seen.add(t)
        t = int(nxt)
        time.sleep(0.25)
    return sorted(set(paths))

# -------------- 병합 & 중복 제거 --------------

def _find_first_key(obj: Any, candidates: Iterable[str]) -> Optional[Any]:
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            for k in candidates:
                if k in x and x[k] not in (None, ""):
                    return x[k]
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return None

def _msg_id(m: Dict[str, Any]) -> Optional[str]:
    v = _find_first_key(m, ["messageId", "id", "chatId", "uuid"])
    return str(v) if v is not None else None

def _msg_time(m: Dict[str, Any]) -> int:
    v = _find_first_key(m, ["playerMessageTime", "messageTime", "time", "timestamp"])
    try: return int(v)
    except Exception: return 0

def _msg_text(m: Dict[str, Any]) -> str:
    v = _find_first_key(m, ["message", "text", "content", "messageText", "msg"])
    return "" if v is None else str(v)

def _sender_id(m: Dict[str, Any]) -> str:
    v = _find_first_key(
        m,
        ["userIdHash","userId","senderId","uid","profileId","channelUserNo","nickname","nick","userName"]
    )
    return "" if v is None else str(v)

def _dedupe_key(m: Dict[str, Any]):
    mid = _msg_id(m) or ""
    return (mid, _msg_time(m), _sender_id(m), _msg_text(m))

def _extract_messages_from_content(content: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for k in ("previousVideoChats", "videoChats"):
        v = content.get(k)
        if isinstance(v, list): out.extend(v)
    return out

def merge_to_single_content(video_id: str, raw_paths: List[str]) -> str:
    # 모든 minimal 청크에서 메시지 수집
    all_msgs: List[Dict[str, Any]] = []
    for p in raw_paths:
        data = _load_gz_json(p)         # {"playerMessageTime": t, "content": {...}}
        content = (data or {}).get("content") or {}
        all_msgs.extend(_extract_messages_from_content(content))

    # 중복 제거
    uniq, seen = [], set()
    for m in all_msgs:
        key = _dedupe_key(m)
        if key in seen: continue
        seen.add(key)
        uniq.append(m)

    # 시간 오름차순 정렬
    uniq.sort(key=_msg_time)

    # 최종 단일 content 작성
    merged = {
        "playerMessageTime": 0,
        "content": {
            "videoChats": uniq,
            "nextPlayerMessageTime": None
        }
    }
    out = f"merged_{video_id}_content.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    return out

# -------------- 엔트리포인트 --------------

def crawl_and_merge_minimal(video_id: str) -> str:
    paths = crawl_all_minimal(video_id)
    return merge_to_single_content(video_id, paths)

if __name__ == "__main__":
    VIDEO_ID = "9428985"  # 대상 비디오 ID로 교체
    out = crawl_and_merge_minimal(VIDEO_ID)
    print("완료:", out)
    print("raw 디렉터리:", os.path.join("raw", VIDEO_ID))
