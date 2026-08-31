"""Vercel 서버리스 함수 — /api/chat 엔드포인트.

Vercel은 PyTorch(sentence-transformers)를 지원하지 않으므로,
검색은 BM25(키워드 기반)로 대체합니다.
LLM은 Groq API(Qwen 3.6 오픈소스 모델)를 사용합니다.
"""

import json
import os
import re
import time

from http.server import BaseHTTPRequestHandler


# ── 코퍼스 (인라인) ──
# Vercel 서버리스에서는 파일 import가 제한적이므로 인라인으로 정의합니다.

def build_corpus():
    """(주)세이프텍 사내 문서를 청크 딕셔너리 리스트로 반환합니다."""
    docs = []

    def add(content, source, doc_id, section):
        docs.append({"content": content, "source": source, "doc_id": doc_id, "section": section})

    # ── 안전관리규정 ──
    s, d = "안전관리규정", "ST-SAF-001"
    add("모든 생산 현장 근무자는 지정된 개인보호구(PPE)를 반드시 착용하여야 한다. 보호구 미착용 시 해당 작업구역 출입이 제한되며, 3회 이상 적발 시 징계 대상이 된다.", s, d, "제2장 개인보호구 제4조")
    add("보호구 종류 및 착용 기준: 안전모 — 생산동, 물류동, 설비 정비 구역에서 항시 착용, 턱끈 반드시 체결. 보안경 — 절삭, 연마, 용접 작업 시 반드시 착용, 도수 보안경은 안전팀에 신청. 안전화 — 생산 현장 전 구역에서 항시 착용, KS 인증 안전화만 허용. 안전화는 입사 시 안전팀 사무실(본관 1층 102호)에서 지급. 방진마스크 — 분진 발생 구역(연마실, 도장실)에서 착용, 필터 주 1회 교체. 귀마개/귀덮개 — 85dB 이상 소음 발생 구역에서 착용, 프레스·단조 작업장 해당. 내화학장갑 — 세척액, 절삭유, 도장액 취급 시 착용, 강산/강알칼리는 부틸고무 장갑. 용접 마스크 — 아크용접 시 차광도 #10~#12, 보조작업자도 차광보안경 착용.", s, d, "제2장 개인보호구 제5조")
    add("신입 사원은 입사일에 안전팀에서 기본 보호구 세트(안전모, 보안경, 안전화, 귀마개)를 수령한다. 보호구 파손 또는 마모 시 안전팀에 교환을 신청하며, 반납 후 교환이 원칙이다. 보호구의 임의 개조, 타인 대여는 금지한다.", s, d, "제2장 개인보호구 제6조")
    add("화재 발생 시 행동 요령: 1. 화재 발견 즉시 가장 가까운 수동 화재경보기를 작동시킨다. 2. 소화기 사용 가능한 초기 화재(불꽃 높이 1m 이내)는 직접 진화를 시도한다. 3. 진화 어려운 경우 즉시 대피하며, 119에 신고한다. 4. 대피 시 엘리베이터를 사용하지 않고 비상계단을 이용한다. 각 건물별 비상 집결지: 본관 — 정문 주차장 A구역, 생산1동 — 서측 잔디밭, 생산2동 — 북측 공터, 물류동 — 동측 하역장 앞 공터. 집결 후 각 부서 반장은 인원 점검을 실시하고 안전팀장에게 보고한다.", s, d, "제3장 비상 대응 제7조")
    add("소화기 사용법: 소화기 위치는 각 작업장 출입구 양쪽, 복도 30m 간격, 전기실·위험물 저장소 입구. 사용 순서: 안전핀 뽑기 → 노즐을 불의 밑동에 향하기 → 손잡이 움켜쥐기 → 빗자루 쓸듯 좌우로 분사 (바람을 등지고 서서 사용). 분말소화기 유효 방사 거리는 약 3~5m이며, 방사 시간은 약 15~20초이다.", s, d, "제3장 비상 대응 제8조")
    add("화학물질 누출 사고 대응: 1. 누출 발견 시 즉시 해당 구역을 이탈하고, 바람이 불어오는 방향(풍상)으로 대피한다. 2. 안전팀 비상 연락처(내선 119 또는 010-9119-0001)로 즉시 보고한다. 3. 누출 물질의 MSDS(물질안전보건자료)를 확인하여 대응한다. MSDS 비치 위치: 각 작업장 입구 게시판, 안전팀 사무실, 사내 인트라넷. 4. 소량 누출(500mL 이하)은 해당 물질용 중화제 또는 흡착재로 처리한다. 5. 대량 누출은 구역을 봉쇄하고 전문 방제 업체(한국환경방제)를 호출한다.", s, d, "제3장 비상 대응 제9조")
    add("화학물질이 피부에 접촉한 경우 응급처치: 1. 즉시 해당 부위를 흐르는 물로 15분 이상 세척한다. 2. 오염된 의복과 보호구는 즉시 제거하되, 피부에 달라붙은 의복은 억지로 떼지 않는다. 3. 세척 후 해당 물질의 MSDS 응급처치 항목을 확인하고, 의무실(본관 1층 105호)로 이동한다. 4. 눈에 접촉한 경우 눈세척기(eyewash station)를 사용하여 최소 15분간 세척한다. 눈세척기 위치: 각 작업장 내 1개소 이상, 도장실·세척실 출입구.", s, d, "제3장 비상 대응 제10조")
    add("사고 보고 체계: 모든 산업재해 및 아차사고는 발생 즉시 직속 상관(반장/조장)에게 구두 보고한다. 구두 보고 후 24시간 이내에 사내 인트라넷의 사고/아차사고 보고서를 작성한다. 보고서 결재 라인: 작성자 → 반장 → 부서장 → 안전팀장 → 공장장. 중대재해(사망, 3개월 이상 요양, 동시 2인 이상 부상)는 안전팀장이 1시간 이내에 관할 노동청에 전화 보고하고, 24시간 이내에 산업재해 발생 보고서를 제출한다.", s, d, "제4장 사고 보고 제11조")
    add("아차사고 보고 의무: 아차사고도 반드시 보고하여야 하며, 보고 건수는 부서 안전 활동 평가의 긍정 지표로 활용한다. 아차사고 보고로 인한 불이익은 일체 없으며, 우수 보고자는 분기별 안전 포상 대상이 된다. 아차사고를 은폐하거나 축소 보고할 경우 징계 대상이 된다.", s, d, "제4장 사고 보고 제12조")
    add("잠금/표시(LOTO) 절차: 설비 정비, 청소, 점검 시 반드시 실시한다. 절차: 1. 정비 대상 설비의 모든 에너지원(전기, 유압, 공압, 열)을 차단한다. 2. 차단 장치에 개인 잠금장치(자물쇠)를 채우고, 작업자 이름과 작업 내용을 기재한 태그를 부착한다. 3. 잔류 에너지가 없음을 확인한다. 4. 정비 완료 후 작업자 본인만이 자신의 잠금장치를 해제할 수 있다. 타인의 잠금장치를 임의로 제거하는 행위는 엄격히 금지되며, 중징계 대상이다.", s, d, "제5장 작업 허가 제14조")

    # ── 설비 조작 SOP ──
    s, d = "설비 조작 SOP", "ST-SOP-001"
    add("CNC 가공기 시작 전 점검 항목 (일상 점검) — 매 교대 시작 전 확인, 점검표(ST-CHK-101)에 기록: 1. 절삭유 탱크 잔량 확인 — 하한선(MIN) 이하 시 보충 (종류: ST-COOL-200). 2. 주축 윤활유 압력 게이지 — 정상: 2.0~3.5 MPa. 3. 에어 컴프레서 압력 — 정상: 0.5~0.7 MPa. 4. 칩 컨베이어 작동 확인. 5. 비상정지 버튼 작동 테스트. 6. 공구 마모 상태 육안 확인. 7. 작업 영역 내 이물질 확인.", s, d, "제1장 CNC 가공기 1.2")
    add("CNC 가공기 기동 절차: 1. 메인 차단기(MCC 패널) ON. 2. CNC 제어판 전원 ON. 3. 원점 복귀: [MENU]→[원점 복귀]→[전축 복귀]→[실행]. 4. MDI 모드에서 주축 저속(500 RPM) 5분 공회전(동절기 10분). 5. 가공 프로그램 로드 후 드라이 런으로 경로 확인. 6. 첫 번째 가공물은 단품 가공 후 치수 측정.", s, d, "제1장 CNC 가공기 1.3")
    add("CNC 가공기 비상정지 및 복구 절차: 비상 시 빨간색 비상정지 버튼(E-STOP)을 누른다. 복구 절차: 1. 원인 확인 및 위험 요소 제거. 2. 비상정지 버튼 시계 방향으로 돌려 리셋. 3. [ALARM]→[RESET]. 4. 원점 복귀 재실행. 5. 설비 일지(ST-LOG-001)에 기록. 6. 충돌 등 손상 의심 시 설비팀 점검 요청(내선 301).", s, d, "제1장 CNC 가공기 1.4")
    add("CNC 가공기 알람 코드 및 조치: E-301 (주축 과부하): 이송 속도 50% 줄이고 공구 상태 확인, 재발 시 설비팀 호출. E-302 (절삭유 수위 부족): 절삭유 보충 후 리셋. E-303 (주축 베어링 온도 이상): 즉시 정지, 30분 냉각 후 재시도, 재발 시 설비팀 호출(내선 301). E-304 (서보 모터 과부하): 수동 모드에서 간섭 확인. E-305 (에어 압력 저하): 컴프레서 확인. E-306 (ATC 오류): 공구 재장착. E-307 (도어 인터록): 안전 도어 닫고 리셋.", s, d, "제1장 CNC 가공기 1.5")
    add("프레스 특별 안전 수칙: 1. 작동 중 금형 내부에 절대로 손을 넣지 않는다. 2. 소재 투입 및 제품 인출은 반드시 전용 공구(집게, 진공 패드) 사용. 3. 양수 조작 장치 버튼 간격 300mm 이상, 임의 변경 금지. 4. 금형 교체 시 슬라이드를 상사점에 고정하고 안전 블록 삽입. 5. 프레스 소음 약 95~100dB — 귀마개 또는 귀덮개 반드시 착용. 6. 이상 소음·진동 시 즉시 비상정지, 설비팀 연락(내선 302).", s, d, "제2장 유압 프레스 2.4")
    add("유압 프레스 알람 코드: P-101 (유압 압력 저하): 유압유 보충, 설비팀 연락. P-102 (유압유 온도 과열): 10분 냉각, 재발 시 설비팀. P-103 (라이트커튼 차단): 장애물 제거 후 리셋. P-104 (양수 조작 불량): 동시 누름 확인, 고장 시 사용 금지. P-105 (과부하): 소재 규격 확인, 설비팀 호출.", s, d, "제2장 유압 프레스 2.5")

    # ── 품질관리기준서 ──
    s, d = "품질관리기준서", "ST-QMS-001"
    add("초물 검사: 매 교대 시작 시, 금형 교체 후, 공정 조건 변경 후 첫 3개 제품은 반드시 초물 검사를 실시한다. 검사 항목: 외관(크랙, 버, 스크래치), 주요 치수 3개소 이상. 초물 합격 전까지 양산 진행을 금지한다.", s, d, "제3장 공정 검사 제4조")
    add("공정 중 검사: 작업자는 매 50개마다 1개씩 자주 검사 실시. 이상 발견 시 즉시 생산 중단, 직전 합격품 이후 전수 검사. 이상 원인 파악 전까지 생산 재개 불가.", s, d, "제3장 공정 검사 제5조")
    add("치수 불량 판정 기준 (KS B ISO 2768-m): 0.5~3mm: ±0.1mm, 3~6mm: ±0.1mm, 6~30mm: ±0.2mm, 30~120mm: ±0.3mm, 120~400mm: ±0.5mm. 측정 장비 교정 주기: 버니어/마이크로미터 6개월, CMM 12개월.", s, d, "제3장 공정 검사 제6조")
    add("부적합(불량) 발생 시 절차: 1. 해당 제품/로트 즉시 격리(적색 라벨 또는 적색 컨테이너). 2. 부적합보고서(ST-NCR) 작성. 3. 시정조치: 원인 분석(5 Why) → 대책 수립 → 실행 → 효과 확인. 4. 고객 클레임 시 8D Report를 48시간 이내 작성.", s, d, "제5장 부적합 관리 제9조")

    # ── 신입 사원 안내서 ──
    s, d = "신입 사원 안내서", "ST-HR-001"
    add("근무 시간: 사무직 — 평일 09:00~18:00, 주 5일. 생산직 2교대 — 주간조 08:00~20:00, 야간조 20:00~08:00. 교대 주기: 1주일 단위. 생산직 3교대 — 조번 06:00~14:00, 중번 14:00~22:00, 석번 22:00~06:00.", s, d, "제2장 근무 안내 2.1")
    add("복장 규정: 생산직은 회사 지급 작업복 착용 의무(입사 시 3벌 지급). 생산 현장 출입 시 사무직도 안전모·안전화·보안경 필수. 반지, 목걸이, 넥타이 등 장신구는 현장에서 착용 금지.", s, d, "제2장 근무 안내 2.3")
    add("식당: 본관 2층 구내식당. 운영 시간 — 조식 06:30~07:30, 중식 12:00~13:00, 석식 18:00~19:00, 야식 00:00~01:00. 사원증 태그 후 이용, 식비 전액 회사 지원. 의무실: 본관 1층 105호, 간호사 상주 평일 09~18시.", s, d, "제3장 복리후생 3.1~3.2")
    add("연차 유급휴가: 입사 1년 미만 매월 1일 발생(최대 11일), 1년 이상 15일, 이후 2년마다 1일 추가(최대 25일). 휴가 신청: 사내 인트라넷 [인사]→[휴가 신청]→직속 상관 승인.", s, d, "제3장 복리후생 3.3")
    add("신입 사원 안전 교육: 입사 후 첫 1주일간 16시간 이수. 1일차: 회사 소개, 안전관리규정, 보호구 지급. 2일차: 화재 대피 훈련, 소화기 실습, 화학물질 취급. 3일차: 담당 설비 SOP 교육. 4~5일차: 품질관리 기초. 미이수 시 현장 배치 불가.", s, d, "제4장 안전 교육")

    # ── 환경안전 수칙 ──
    s, d = "환경안전 수칙", "ST-ENV-001"
    add("화학물질 취급 안전 수칙: 절삭유/방청유: 니트릴 장갑 + 보안경. 아세톤/유기용제: 내화학장갑 + 방독마스크(유기가스용) + 보안경. 도장액: 전면형 방독마스크 + 내화학장갑 + 보호복. MSDS 비치 위치: 각 작업장 입구 게시판, 안전팀 사무실, 사내 인트라넷.", s, d, "제1장 화학물질 관리 제2~3조")
    add("폐기물 분류: 일반 폐기물(흰색 수거함), 폐유류(노란색 드럼통), 폐용제(빨간색 드럼통), 금속 스크랩(전용 컨테이너, 알루미늄/철강 분리). 폐수는 폐수처리시설로, 하수구 배출 절대 금지.", s, d, "제2장 폐기물 관리 제4~5조")

    # ── 비상 연락망 ──
    s, d = "비상 연락망", "ST-EMG-001"
    add("사내 비상 연락처: 화재/산업재해/화학물질 누출 → 안전환경팀(내선 119, 비상폰 010-9119-0001). 설비 고장 → 설비팀(생산1동 내선 301, 생산2동 내선 302). 품질 이상 → 품질관리팀(내선 401). 의무실(내선 105). 사원증 분실 → 인사팀(내선 201).", s, d, "제1장 사내 연락처 제1조")
    add("비상 방송 코드: 코드 레드 — 화재. 코드 블루 — 인명 사고(중상). 코드 옐로 — 화학물질 누출. 코드 그린 — 상황 해제. 코드 레드/옐로 시 전 건물 비상벨 작동.", s, d, "제3장 비상 방송 제8~9조")

    # ── FAQ ──
    s, d = "신입 사원 FAQ", "ST-FAQ-001"
    add("Q: 설비에서 알람이 울리면? A: 1. 알람 코드 확인 → 2. SOP 알람 코드표에서 원인·조치 확인 → 3. 직접 조치 가능하면 조치 후 리셋 → 4. 어려우면 설비팀 연락(생산1동 내선 301, 생산2동 내선 302). 원인 모르면 절대 임의 리셋하지 말 것.", s, d, "설비/작업 Q5")
    add("Q: 불량이 나왔을 때? A: 즉시 생산 중단 → 불량품 격리(적색 라벨/적색 컨테이너) → 직전 합격품 이후 전수 검사 → 반장 보고 → 원인 파악 전까지 생산 미재개.", s, d, "품질 Q9")
    add("Q: 교대 근무 시간? A: 2교대 — 주간조 08:00~20:00, 야간조 20:00~08:00, 1주일 단위. 3교대 — 조번 06:00~14:00, 중번 14:00~22:00, 석번 22:00~06:00. 교대 시작 15분 전까지 도착하여 인수인계.", s, d, "근무/생활 Q12")

    return docs


# ── BM25 검색 ──

def tokenize_korean(text):
    """간단한 한국어 토크나이저 (공백 + 2~3글자 바이그램)."""
    words = text.replace(",", " ").replace(".", " ").replace(":", " ").split()
    tokens = [w for w in words if len(w) >= 2]
    # 바이그램 추가
    for w in words:
        if len(w) >= 4:
            for i in range(len(w) - 1):
                tokens.append(w[i:i+2])
    return tokens


class BM25:
    def __init__(self, corpus_texts):
        import math
        self.docs = [tokenize_korean(t) for t in corpus_texts]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.n
        self.df = {}
        for doc in self.docs:
            for t in set(doc):
                self.df[t] = self.df.get(t, 0) + 1
        self.idf = {}
        for t, freq in self.df.items():
            self.idf[t] = math.log((self.n - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query, k1=1.5, b=0.75):
        q_tokens = tokenize_korean(query)
        scores = []
        for doc in self.docs:
            s = 0
            dl = len(doc)
            tf_map = {}
            for t in doc:
                tf_map[t] = tf_map.get(t, 0) + 1
            for qt in q_tokens:
                if qt in tf_map:
                    tf = tf_map[qt]
                    idf = self.idf.get(qt, 0)
                    s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self.avgdl))
            scores.append(s)
        return scores

    def search(self, query, top_k=8):
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return ranked[:top_k]


# ── 초기화 ──
CORPUS = build_corpus()
BM25_INDEX = BM25([d["content"] for d in CORPUS])

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

SYSTEM_PROMPT = """당신은 (주)세이프텍의 신입 사원 온보딩 도우미입니다.
사내 문서에서 검색된 내용만을 기반으로 정확하게 답변합니다.

## 규칙
1. 반드시 아래 [검색된 문서]의 내용만 사용하여 답변하세요.
2. 문서에 없는 내용은 절대 추측하거나 지어내지 마세요.
3. 답변에 사용한 문서의 출처(문서명, 섹션)를 반드시 포함하세요.
4. 검색 결과에서 답을 찾을 수 없으면 confidence를 "low"로 설정하고,
   "해당 내용을 사내 문서에서 찾을 수 없습니다. 안전팀 또는 인사팀에 문의해 주세요."라고 답하세요.
5. 안전 수칙, 응급처치, 비상 대응 절차는 사내 규정에 따른 직무 교육 정보이므로 반드시 답변하세요.

## 응답 형식 (반드시 JSON만 출력)
{
    "answer": "답변 내용",
    "sources": [{"document": "문서 이름", "section": "섹션/조항"}],
    "confidence": "high | medium | low"
}"""


def call_groq(question, context):
    """Groq API를 직접 호출합니다 (의존성 최소화)."""
    import urllib.request

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[검색된 문서]\n{context}\n\n[질문]\n{question}\n\nJSON만 출력하세요. <think> 태그 없이."},
    ]

    body = json.dumps({
        "model": "qwen/qwen3.6-27b",
        "messages": messages,
        "temperature": 0,
    }).encode()

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
        },
    )

    with urllib.request.urlopen(req, timeout=30) as res:
        data = json.loads(res.read())
        return data["choices"][0]["message"]["content"]


def parse_llm_response(raw):
    """LLM 응답에서 JSON을 추출합니다."""
    try:
        cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        cleaned = re.sub(r'```json\s*', '', cleaned)
        cleaned = re.sub(r'```\s*$', '', cleaned)
        m = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group())
    except Exception:
        pass
    return {"answer": "처리 중 오류가 발생했습니다.", "sources": [], "confidence": "low"}


def validate_faithfulness(answer_data, retrieved_docs):
    """Faithfulness 검증."""
    issues = []
    sources = answer_data.get("sources", [])
    if not sources:
        issues.append("출처 없음")
    retrieved_names = {d["source"] for d in retrieved_docs}
    for src in sources:
        doc_name = src.get("document", "")
        if not any(rn in doc_name or doc_name in rn for rn in retrieved_names):
            issues.append(f"출처 '{doc_name}' 불일치")
    return len(issues) == 0, issues


def handle_chat(question):
    """RAG 파이프라인 실행: 검색 → 생성 → 검증."""
    # 1. BM25 검색
    top_indices = BM25_INDEX.search(question, top_k=8)
    retrieved = [CORPUS[i] for i in top_indices]

    context_parts = []
    for i, doc in enumerate(retrieved, 1):
        context_parts.append(f"[{i}] 출처: {doc['source']} — {doc['section']}\n내용: {doc['content']}")
    context = "\n\n".join(context_parts)

    # 2. LLM 생성
    raw = call_groq(question, context)
    answer_data = parse_llm_response(raw)

    # 3. Faithfulness 검증
    is_faithful, issues = validate_faithfulness(answer_data, retrieved)

    return {
        "answer": answer_data.get("answer", ""),
        "sources": answer_data.get("sources", []),
        "confidence": answer_data.get("confidence", "low"),
        "is_faithful": is_faithful,
        "retry_count": 0,
    }


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(content_length))
        question = body.get("question", "")

        if not question:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "질문을 입력하세요."}).encode())
            return

        if not GROQ_API_KEY:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "GROQ_API_KEY가 설정되지 않았습니다."}).encode())
            return

        try:
            result = handle_chat(question)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode())
        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}, ensure_ascii=False).encode())
