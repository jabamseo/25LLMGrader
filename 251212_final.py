import streamlit as st
import pandas as pd
import io
import json
import base64
import openpyxl
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from operator import itemgetter

# 1. 페이지 설정
st.set_page_config(page_title="과학 논술 채점 도우미", layout="wide")

# ==========================================
# 1. 유틸리티 함수 정의
# ==========================================

def check_api_key(api_key):
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=api_key)
        llm.invoke("test")
        return True
    except Exception:
        return False

def perform_ocr(api_key, image_file):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.0, google_api_key=api_key)
    image_file.seek(0)
    file_bytes = image_file.read()
    encoded_data = base64.b64encode(file_bytes).decode("utf-8")
    mime_type = image_file.type
    message = HumanMessage(
        content=[
            {"type": "text", "text": "이미지의 텍스트를 정확히 추출해줘. 줄바꿈 유지."},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded_data}"}}
        ]
    )
    response = llm.invoke([message])
    return response.content

def highlight_text(text, highlights):
    if not highlights:
        return text
    for item in highlights:
        target = item.get("quoted_text", "")
        sentiment = item.get("type", "")
        if target and target in text:
            if sentiment == 'good':
                style = "background-color: #ffdce0; color: #d90000; font-weight:bold; padding: 2px 4px; border-radius: 4px;"
                tooltip = "우수함"
            elif sentiment == 'bad':
                style = "background-color: #e3f2fd; color: #0033cc; font-weight:bold; padding: 2px 4px; border-radius: 4px;"
                tooltip = "보완 필요"
            else:
                continue
            replacement = f'<span style="{style}" title="{tooltip}">{target}</span>'
            text = text.replace(target, replacement)
    return text

# [UI 렌더링 함수 분리] -> 재사용을 위함
def display_evaluation_result(result_data):
    """저장된 데이터를 받아 화면에 그리는 함수"""
    s_name = result_data['이름']
    s_answer = result_data['답안']
    # JSON 파싱된 결과 사용
    parsed_json = result_data['parsed_json']
    
    criteria_results = parsed_json.get("criteria_results", [])
    total_review = parsed_json.get("total_review", "")
    strengths = parsed_json.get("strengths", "")
    weaknesses = parsed_json.get("weaknesses", "")
    highlights = parsed_json.get("highlights", [])

    # 마크다운 생성
    report_md = "## 학생 답안 최종 평가서\n"
    for c_item in criteria_results:
        report_md += f"### [{c_item.get('name')}]\n"
        report_md += f"* **최종 등급**: {c_item.get('grade')}\n"
        report_md += f"* **상세 의견**: {c_item.get('feedback')}\n\n"
    
    report_md += "---\n"
    report_md += f"### 총평\n{total_review}\n\n"
    report_md += f"### 잘한 점\n{strengths}\n\n"
    report_md += f"### 보완할 점\n{weaknesses}"

    # 화면 출력
    with st.expander(f"📊 {s_name} 학생 평가 결과", expanded=True):
        c1, c2 = st.columns([1, 1])
        with c1:
            st.caption("학생 답안 분석 (🔴우수 / 🔵보완)")
            highlighted_html = highlight_text(s_answer, highlights)
            st.markdown(f"""<div style="background-color:#f9f9f9; padding:15px; border-radius:10px; border:1px solid #ddd; line-height:1.6;">{highlighted_html}</div>""", unsafe_allow_html=True)
        with c2:
            st.caption("상세 평가서")
            st.markdown(report_md)


def get_grading_chain(api_key, rubric_text):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.0, google_api_key=api_key)
    
    # 1. 개별 선생님용 프롬프트
    base_prompt = f"기준:\n{rubric_text}\n\n위 기준에 맞춰 다음 답안을 평가하시오."
    
    grader_prompt1 = ChatPromptTemplate.from_messages([
        ("system", "당신은 엄격하고 공정한 과학 선생님입니다. " + base_prompt),
        ("human", "문제: {question}\n학생 답안: {student_answer}")
    ])
    grader_prompt2 = ChatPromptTemplate.from_messages([
        ("system", "당신은 학생의 장점을 찾아주는 관대한 과학 선생님입니다. " + base_prompt),
        ("human", "문제: {question}\n학생 답안: {student_answer}")
    ])
    grader_prompt3 = ChatPromptTemplate.from_messages([
        ("system", "당신은 논리적이고 분석적인 과학 선생님입니다. " + base_prompt),
        ("human", "문제: {question}\n학생 답안: {student_answer}")
    ])

    # 2. 최종 취합자 프롬프트 (수정됨: 리포트 양식 명시)
    head_teacher_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        당신은 채점 위원장입니다. 3명의 선생님 평가를 종합하여 최종 결과를 작성하세요.

        [출력 데이터 형식 (JSON)]
        반드시 아래와 같은 **JSON 구조**로 출력하세요. 마크다운 없이 순수 JSON만 출력하세요.
        
        **중요:** `criteria_results` 리스트에는 아래 [채점 기준] 섹션에 정의된 **모든 평가 항목**이 하나도 빠짐없이 포함되어야 합니다.
        
        {{
            "criteria_results": [
                {{
                    "name": "평가 항목 이름 (채점 기준에 있는 항목명 그대로)",
                    "grade": "우수/보통/미흡",
                    "feedback": "해당 항목에 대한 상세 평가 의견"
                }},
                ... (채점 기준에 있는 모든 항목에 대해 반복)
            ],
            "total_review": "전체 총평 텍스트",
            "strengths": "잘한 점 텍스트",
            "weaknesses": "보완할 점 텍스트",
            "highlights": [
                {{
                    "quoted_text": "학생 답안 중 칭찬할 만한 문장 원문",
                    "type": "good"
                }},
                {{
                    "quoted_text": "학생 답안 중 부족하거나 틀린 문장 원문",
                    "type": "bad"
                }}
            ]
        }}
        
        [채점 기준]
        {rubric_text}
        """),
        ("human", """
        [문제]: {question}
        [학생 답안]: {student_answer}
        [엄격한 평가]: {review_1}
        [관대한 평가]: {review_2}
        [분석적 평가]: {review_3}
        """)
    ])

    map_chain = RunnableParallel(
        review_1=grader_prompt1 | llm,
        review_2=grader_prompt2 | llm,
        review_3=grader_prompt3 | llm
    )

    final_chain = (
        RunnableParallel(
            reviews=map_chain, 
            question=itemgetter("question"),
            student_answer=itemgetter("student_answer")
        )
        | (lambda x: {
            "review_1": x["reviews"]["review_1"].content,
            "review_2": x["reviews"]["review_2"].content,
            "review_3": x["reviews"]["review_3"].content,
            "question": x["question"],
            "student_answer": x["student_answer"],
            "rubric_text": rubric_text
        })
        | head_teacher_prompt
        | llm
        | JsonOutputParser()
    )
    return final_chain

# ==========================================
# 2. 세션 상태 초기화 및 로그인
# ==========================================

if "is_logged_in" not in st.session_state:
    st.session_state.is_logged_in = False
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "student_data" not in st.session_state:
    st.session_state.student_data = pd.DataFrame(columns=["이름", "답안"])
# [추가] 채점 결과를 저장할 세션 변수
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = []

# --- [화면 1] 로그인(API 키 입력) ---
if not st.session_state.is_logged_in:
    st.title("🔐 과학 논술 채점 도우미 로그인")
    st.markdown("Google AI Studio에서 발급받은 API Key를 입력해야 다음 단계로 진행할 수 있습니다.")

    input_key = st.text_input("Google API Key", type="password")
    if st.button("검증 및 시작하기"):
        if check_api_key(input_key):
            st.session_state.api_key = input_key
            st.session_state.is_logged_in = True
            st.rerun()
        else:
            st.error("유효하지 않은 API Key입니다.")
    st.stop() 

# ==========================================
# 3. 메인 앱
# ==========================================

st.sidebar.success("✅ API 인증 완료")
if st.sidebar.button("로그아웃"):
    st.session_state.is_logged_in = False
    st.session_state.api_key = ""
    st.rerun()

st.title("🧪 과학 논술형 평가 도우미")
tab1, tab2 = st.tabs(["📝 문제 및 루브릭 설정", "🎓 학생 답안 관리 및 채점"])

# [TAB 1] 설정
with tab1:
    st.subheader("1. 논술 문제 입력")
    st.info("과학 논술형 평가에 사용한 문제를 입력하시오.")
    question_input = st.text_area("문제 내용", height=100, placeholder="예: 지구 온난화의 원인과 해결방안을 서술하시오.")

    st.subheader("2. 채점 기준(Rubric)")
    st.info("과학 논술형 평가문항을 채점하기 위한 기준을 입력하시오 (미입력 시 기본값 사용).")
    default_rubric = pd.DataFrame([
        {"평가 항목": "과학적 사실성", "우수 기준": "핵심 개념 정확, 오개념 없음", "보통 기준": "전반적 이해, 사소한 오류", "미흡 기준": "심각한 오개념 존재"},
        {"평가 항목": "논리적 타당성", "우수 기준": "주장-근거 연결 명확", "보통 기준": "연결 다소 부족", "미흡 기준": "근거 누락 또는 모순"},
        {"평가 항목": "의사소통 능력", "우수 기준": "과학적 용어 적절 사용", "보통 기준": "일상 용어 혼용", "미흡 기준": "의미 전달 불명확"}
    ])
    edited_rubric = st.data_editor(default_rubric, num_rows="dynamic", use_container_width=True)

# [TAB 2] 채점
with tab2:
    st.info("다양한 방식으로 학생 답안을 입력할 수 있습니다.")

    with st.expander("데이터 입력 도구 (파일/OCR/직접입력)", expanded=True):
        tab_sub1, tab_sub2, tab_sub3 = st.tabs(["📂 파일 업로드", "📷 OCR", "✍️ 직접 입력"])

        # --- [기능 1] 엑셀/CSV 파일 업로드 ---
        with tab_sub1:
            uploaded_file = st.file_uploader("엑셀/CSV 업로드", type=['xlsx', 'csv'])
            if uploaded_file and st.button("파일 추가"):
                try:
                    df_up = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                    st.session_state.student_data = pd.concat([st.session_state.student_data, df_up.iloc[:, :2].set_axis(["이름", "답안"], axis=1)], ignore_index=True)
                    st.success("추가 완료")
                    st.rerun()
                except: st.error("파일 형식 오류")

        # --- [기능 2] OCR (이미지 업로드) ---
        with tab_sub2:
            o_name = st.text_input("학생 이름(OCR)")
            o_file = st.file_uploader("이미지 업로드", type=['png', 'jpg'])
            if st.button("텍스트 추출") and o_name and o_file:
                with st.spinner("OCR 중..."):
                    txt = perform_ocr(st.session_state.api_key, o_file)
                    st.session_state.student_data = pd.concat([st.session_state.student_data, pd.DataFrame([{"이름": o_name, "답안": txt}])], ignore_index=True)
                    st.rerun()
        
        # --- [기능 3] 직접 입력 ---
        with tab_sub3:
            d_name = st.text_input("이름")
            d_ans = st.text_area("답안")
            if st.button("입력 추가") and d_name and d_ans:
                st.session_state.student_data = pd.concat([st.session_state.student_data, pd.DataFrame([{"이름": d_name, "답안": d_ans}])], ignore_index=True)
                st.rerun()

    st.divider()

    # 4. 데이터 확인 및 편집
    st.markdown("#### 📋 채점 대상 목록")
    edited_df = st.data_editor(st.session_state.student_data, num_rows="dynamic", use_container_width=True)
    st.session_state.student_data = edited_df

    # =========================================================
    # 채점 로직 (수정됨: 상태 유지 및 렌더링 분리)
    # =========================================================
    
    start_grading = st.button("🚀 전체 채점 시작", type="primary")

    if start_grading:
        valid_rows = edited_df[edited_df["답안"].str.strip() != ""]
        if valid_rows.empty or not question_input:
            st.warning("문제와 답안 데이터를 확인하세요.")
        else:
            # 기존 결과 초기화
            st.session_state.evaluation_results = []
            
            rubric_text = ""
            for _, row in edited_rubric.iterrows():
                rubric_text += f"- {row['평가 항목']}: (우수) {row['우수 기준']} / (미흡) {row['미흡 기준']}\n"
            
            try:
                chain = get_grading_chain(st.session_state.api_key, rubric_text)
            except Exception as e:
                st.error(f"설정 오류: {e}")
                st.stop()
            
            progress_bar = st.progress(0)
            status_container = st.empty() # 진행상황 표시용

            for i, (idx, row) in enumerate(valid_rows.iterrows()):
                s_name = row['이름']
                s_answer = row['답안']
                
                status_container.info(f"⏳ Running: {s_name} 학생 평가 중... ({i+1}/{len(valid_rows)})")
                
                try:
                    # 1. AI 호출
                    result_json = chain.invoke({
                        "question": question_input,
                        "student_answer": s_answer
                    })
                    
                    # 2. 결과 데이터 구조화하여 저장
                    result_data = {
                        "이름": s_name,
                        "답안": s_answer,
                        "parsed_json": result_json # AI 전체 응답 저장
                    }
                    
                    # 세션에 추가
                    st.session_state.evaluation_results.append(result_data)
                    
                    # 3. 화면에 즉시 렌더링 (진행 중에 볼 수 있도록)
                    display_evaluation_result(result_data)

                except Exception as e:
                    st.error(f"{s_name} 오류: {e}")
                
                progress_bar.progress((i + 1) / len(valid_rows))
            
            status_container.success("✅ 모든 채점이 완료되었습니다!")

    # [중요] 채점 버튼을 누르지 않았더라도(리런 발생 시), 저장된 결과가 있으면 화면에 표시
    elif st.session_state.evaluation_results:
        st.success("✅ 이전 채점 결과가 로드되었습니다.")
        for result_data in st.session_state.evaluation_results:
            display_evaluation_result(result_data)

    # =========================================================
    # 엑셀 다운로드 (저장된 세션 데이터 활용)
    # =========================================================
    if st.session_state.evaluation_results:
        final_results_for_excel = []
        
        # 세션 데이터 -> 엑셀용 리스트 변환
        for item in st.session_state.evaluation_results:
            parsed = item['parsed_json']
            excel_row = {"이름": item['이름'], "답안": item['답안']}
            
            # 동적 컬럼 생성
            for c_item in parsed.get("criteria_results", []):
                c_name = c_item.get("name", "항목")
                excel_row[f"[{c_name}] 등급"] = c_item.get("grade", "")
                excel_row[f"[{c_name}] 상세의견"] = c_item.get("feedback", "")
            
            excel_row["총평"] = parsed.get("total_review", "")
            excel_row["잘한 점"] = parsed.get("strengths", "")
            excel_row["보완할 점"] = parsed.get("weaknesses", "")
            
            final_results_for_excel.append(excel_row)

        # 엑셀 다운로드 버튼
        if final_results_for_excel:
            res_df = pd.DataFrame(final_results_for_excel)
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                res_df.to_excel(writer, index=False, sheet_name='상세채점결과')
                worksheet = writer.sheets['상세채점결과']
                worksheet.set_column('A:B', 20)
                worksheet.set_column('C:Z', 30)
            
            processed_data = output.getvalue()
            st.download_button(
                label="📥 상세 결과 엑셀 다운로드",
                data=processed_data,
                file_name="AI_상세채점결과.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )