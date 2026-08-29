"""
سَكينة -- واجهة Streamlit بهوية بصرية إسلامية (بيج وزيتوني)
====================================================
"""

import os
import streamlit as st
from hadith_search import get_retriever, RELEVANCE_THRESHOLD

# --- ضبط إعدادات الصفحة ---
st.set_page_config(
    page_title="سَكينة",
    page_icon="🕌",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- تحميل النموذج وتثبيته في الذاكرة لتفادي إعادة التحميل عند كل بحث ---
@st.cache_resource
def load_retriever():
    return get_retriever()

# --- الهوية البصرية وتنسيقات CSS المخصصة ---
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;900&display=swap');

html, body, [class*="css"], div, p, span, h1, h2, h3, h4, input, button {
    font-family: 'Tajawal', sans-serif !important;
    direction: rtl;
    text-align: right;
}

/* خلفية التطبيق العامة */
.stApp {
    background-color: #FBF5E8;
}

/* الشريط العلوي الزخرفي */
#sakina-header {
    background: linear-gradient(135deg, #FBF5E8 60%, #6B7A4F 60.5%);
    border: 1px solid #C7A552;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
#sakina-header::before {
    content: "";
    position: absolute;
    inset: 0;
    border: 2px solid #C7A552;
    border-radius: 14px;
    margin: 6px;
    pointer-events: none;
}
#sakina-title {
    font-size: 44px;
    font-weight: 900;
    color: #F7EFDA;
    margin: 0;
    text-align: right;
}
#sakina-subtitle {
    font-size: 16px;
    color: #EDE2C2;
    margin-top: 6px;
    text-align: right;
}

/* شريط التنبيه والعتبة */
#threshold-note {
    background: #F3ECDA;
    border: 1px dashed #C7A552;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 14px;
    color: #5A5140;
    text-align: right;
    margin-top: 15px;
    margin-bottom: 25px;
}

/* تنسيق أزرار الأفكار المقترحة */
div.stButton > button {
    background-color: #FFFDF8 !important;
    border: 1px solid #C7A552 !important;
    color: #4F5C36 !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    width: 100%;
}
div.stButton > button:hover {
    background-color: #6B7A4F !important;
    color: #FBF5E8 !important;
    border-color: #6B7A4F !important;
}

/* تنسيق زر البحث الرئيسي */
div[data-testid="stButton"] button[kind="primary"] {
    background-color: #6B7A4F !important;
    color: #FBF5E8 !important;
    border: 1px solid #586640 !important;
}

/* بطاقة نتائج الحديث */
.hadith-card {
    background-color: #FFFDF8;
    border: 1px solid #D8CDA6;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}
.hadith-title {
    color: #4F5C36;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 8px;
}
.hadith-meta {
    font-size: 14px;
    color: #6B7A4F;
    margin-bottom: 12px;
}
.hadith-text {
    background-color: #F8F2E2;
    border-right: 4px solid #C7A552;
    padding: 12px 16px;
    border-radius: 6px;
    font-size: 16px;
    color: #3A3226;
    line-height: 1.8;
}
.hadith-source {
    font-size: 13px;
    color: #6B7A4F;
    margin-top: 10px;
    font-style: italic;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- ترويسة الواجهة ---
st.markdown(
    """
    <div id="sakina-header">
        <div id="sakina-title">سَـكِـيـنَـة</div>
        <div id="sakina-subtitle">
            اكتب ما تشعر به الآن، وسنطلعك على أحاديث نبوية صحيحة ذات صلة بحالتك
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- الاستفسارات المقترحة ---
SUGGESTED_QUERIES = [
    "حاسس اني بذنب كتير وخايف من كثر ذنوبي",
    "غرقان بالديون وما لاقيت حل",
    "توفي زوجي وانا مش عارفة شو اسوي",
]

# تهيئة شريط المدخلات في الـ Session State
if "user_query" not in st.session_state:
    st.session_state["user_query"] = ""

def set_query(q):
    st.session_state["user_query"] = q

# --- حقل المدخلات ---
query_input = st.text_input(
    label="ماذا تشعر؟",
    placeholder="مثال: حاسس اني بذنب كتير وخايف من كثر ذنوبي",
    value=st.session_state["user_query"],
    key="current_input",
)

col1, col2 = st.columns([2, 1])
with col1:
    search_clicked = st.button("ابحث عن حديث", type="primary", use_container_width=True)
with col2:
    if st.button("مسح", use_container_width=True):
        st.session_state["user_query"] = ""
        st.rerun()

st.write("**استفسارات مقترحة:**")
cols = st.columns(len(SUGGESTED_QUERIES))
for idx, q in enumerate(SUGGESTED_QUERIES):
    with cols[idx]:
        if st.button(q, key=f"sug_{idx}", use_container_width=True):
            set_query(q)
            st.rerun()

# --- ملاحظة العتبة ---
st.markdown(
    f"""
    <div id="threshold-note">
    يعرض النظام حديثاً واحداً حتى ثلاثة أحاديث، فقط إذا تجاوزت درجة صلتها
    بالاستفسار حدَّ العتبة المعتمد <b>{RELEVANCE_THRESHOLD}</b>.
    أي استفسار غير متعلق بحالة شعورية (كالطقس أو الرياضة) سترجع نتائجه
    دون هذا الحد، فلا يُعرض له أي حديث.
    </div>
    """,
    unsafe_allow_html=True,
)

# --- منطق البحث والنتائج ---
active_query = query_input.strip()

if search_clicked or (active_query and active_query != st.session_state.get("last_searched", "")):
    st.session_state["last_searched"] = active_query
    
    if not active_query:
        st.warning("الرجاء كتابة ما تشعر به أولاً.")
    else:
        with st.spinner("جاري الاسترجاع والتحليل..."):
            retriever = load_retriever()
            hits = retriever.search(active_query)

        if not hits:
            st.error(
                f"### لم يتم العثور على حديث ذي صلة كافية\n\n"
                f"جميع النتائج المُسترجَعة كانت دون حد العتبة المعتمد "
                f"({RELEVANCE_THRESHOLD}). حاول إعادة صياغة شعورك بشكل أوضح "
                "(مثال: القلق، الحزن، الغضب، الديون، فقدان شخص عزيز...)."
            )
        else:
            for h in hits:
                st.markdown(
                    f"""
                    <div class="hadith-card">
                        <div class="hadith-title">#### {h['topic']}</div>
                        <div class="hadith-meta">
                            <b>التصنيف:</b> {h['label']} &nbsp;&nbsp;|&nbsp;&nbsp;
                            <b>درجة الصلة:</b> {h['score']}
                        </div>
                        <div class="hadith-text">{h['matn_no_tashkeel']}</div>
                        <div class="hadith-source">المصدر: {h['source']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
