"""
سَكينة -- واجهة Gradio بهوية بصرية إسلامية (بيج وزيتوني)
====================================================

هذا الملف واجهة عرض فقط: كل منطق الاسترجاع (embeddings, reranking,
threshold...) يبقى كما هو في hadith_search.py -- هذا الملف يستورده
ولا يعدّل أي شيء في خط الأنابيب.

طريقة التفعيل (نفس الخطوات موجودة أيضاً داخل الواجهة، في قسم
"كيف تُفعَّل الواجهة؟"):

    1) pip install gradio chromadb sentence-transformers google-genai
    2) تأكد من وجود قاعدة chroma_db_test/ (شغّل Embed_test_set.py إن لم تكن موجودة)
    3) (اختياري) export GEMINI_API_KEY="..."  لتفعيل تحويل اللهجة عبر Gemini
       -- بدونه سيعمل النظام تلقائياً بالنسخة الاحتياطية (regex fallback)
    4) python app.py
    5) افتح الرابط المحلي الذي يطبعه Gradio في المتصفح
"""

import gradio as gr
from hadith_search import get_retriever, RELEVANCE_THRESHOLD

RETRIEVER = None  # يُحمَّل عند أول استفسار حتى تفتح الواجهة فوراً

# أمثلة استفسارات مقترحة -- عيّنة متنوعة من المواضيع السبعة في المجموعة
SUGGESTED_QUERIES = [
    "حاسس اني بذنب كتير وخايف من كثر ذنوبي",
    "غرقان بالديون وما لاقيت حل",
    "توفي زوجي وانا مش عارفة شو اسوي",
]

# --- الهوية البصرية: بيج / زيتوني / ذهبي، بنفس روح الصورة المرجعية ---
THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.olive if hasattr(gr.themes.colors, "olive") else gr.themes.colors.green,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Tajawal"), "Arial", "sans-serif"],
).set(
    body_background_fill="#FBF5E8",
    body_background_fill_dark="#FBF5E8",
    background_fill_primary="#FFFDF8",
    background_fill_secondary="#F3ECDA",
    border_color_primary="#C7A552",
    button_primary_background_fill="#6B7A4F",
    button_primary_background_fill_hover="#586640",
    button_primary_text_color="#FBF5E8",
    button_secondary_background_fill="#FFFDF8",
    button_secondary_border_color="#C7A552",
    button_secondary_text_color="#4F5C36",
    block_background_fill="#FFFDF8",
    block_border_color="#D8CDA6",
    block_title_text_color="#4F5C36",
    block_label_text_color="#6B7A4F",
    input_background_fill="#FFFDF8",
    input_border_color="#D8CDA6",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;900&display=swap');

* { font-family: 'Tajawal', sans-serif !important; }

.gradio-container {
    background: #FBF5E8 !important;
    max-width: 900px !important;
    margin: auto !important;
}

/* شريط علوي زخرفي يحاكي الغلاف المرجعي */
#sakina-header {
    background: linear-gradient(135deg, #FBF5E8 60%, #6B7A4F 60.5%);
    border: 1px solid #C7A552;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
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

/* الكتلة التالية تستبدل متغيرات Gradio اللونية الافتراضية (الأخضر الفاتح)
   بلوحة الألوان الزيتونية/الذهبية المعتمدة في هذا المشروع */
:root, .dark {
    --color-accent: #6B7A4F !important;
    --color-accent-soft: #E4E0C9 !important;
    --block-label-background-fill: #6B7A4F !important;
    --block-label-text-color: #FBF5E8 !important;
    --block-label-border-color: #6B7A4F !important;
    --button-primary-background-fill: #6B7A4F !important;
    --button-primary-background-fill-hover: #586640 !important;
    --button-primary-text-color: #FBF5E8 !important;
    --button-primary-border-color: #6B7A4F !important;
    --button-primary-background-fill-dark: #6B7A4F !important;
    --border-color-accent: #C7A552 !important;
    --border-color-accent-subdued: #D8CDA6 !important;
    --input-border-color-focus: #6B7A4F !important;
}

/* بطاقة زيتونية للأزرار المقترحة */
.suggested-btn button {
    background: #FFFDF8 !important;
    border: 1px solid #C7A552 !important;
    color: #4F5C36 !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
}
.suggested-btn button:hover {
    background: #6B7A4F !important;
    color: #FBF5E8 !important;
    border-color: #6B7A4F !important;
}

/* شريط العتبة */
#threshold-note {
    background: #F3ECDA;
    border: 1px dashed #C7A552;
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 14px;
    color: #5A5140;
    text-align: right;
}

/* منطقة النتائج */
#results-box {
    border: 1px solid #D8CDA6 !important;
    border-radius: 12px !important;
    background: #FFFDF8 !important;
}
#results-box, #results-box * {
    color: #3A3226 !important;
    opacity: 1 !important;
}
#results-box h4 {
    color: #4F5C36 !important;
    font-weight: 700 !important;
}
#results-box blockquote {
    color: #3A3226 !important;
    border-right: 3px solid #C7A552 !important;
    border-left: none !important;
    padding-right: 12px !important;
    margin: 10px 0 !important;
    background: #F8F2E2 !important;
    border-radius: 6px;
    padding: 10px 12px;
}
#results-box em {
    color: #6B7A4F !important;
}

footer { display: none !important; }
"""


def format_hits(hits, query):
    if not query.strip():
        return "الرجاء كتابة ما تشعر به أولاً."

    if not hits:
        return (
            "### لم يتم العثور على حديث ذي صلة كافية\n\n"
            f"جميع النتائج المُسترجَعة كانت دون حد العتبة المعتمد "
            f"({RELEVANCE_THRESHOLD}). حاول إعادة صياغة شعورك بشكل أوضح "
            "(مثال: القلق، الحزن، الغضب، الديون، فقدان شخص عزيز...)."
        )

    blocks = []
    for h in hits:
        blocks.append(
            f"#### {h['topic']}\n"
            f"**التصنيف:** {h['label']}&nbsp;&nbsp;|&nbsp;&nbsp;"
            f"**درجة الصلة:** {h['score']}\n"
            f"> {h['matn_no_tashkeel']}\n\n"
            f"*المصدر: {h['source']}*"
        )
    return "\n\n---\n\n".join(blocks)


def respond(query: str):
    global RETRIEVER
    query = (query or "").strip()
    if not query:
        return "الرجاء كتابة ما تشعر به أولاً."

    if RETRIEVER is None:
        RETRIEVER = get_retriever()

    hits = RETRIEVER.search(query)
    return format_hits(hits, query)


def use_suggestion(text):
    return text


with gr.Blocks(theme=THEME, css=CUSTOM_CSS, title="سَكينة") as demo:

    gr.HTML(
        """
        <div id="sakina-header">
    <div id="sakina-title">سَـكِـيـنَـة</div>
    <div id="sakina-subtitle">
        اكتب ما تشعر به الآن، وسنطلعك على أحاديث نبو<span style="color: #65744A;">ية صحيحة ذات صلة بحالتك </span>
    </div>
    </div>
        """
    )

    with gr.Row():
        query_box = gr.Textbox(
            label="ماذا تشعر؟",
            placeholder="مثال: حاسس اني بذنب كتير وخايف من كثر ذنوبي",
            lines=2,
            rtl=True,
            text_align="right",
        )

    with gr.Row():
        submit_btn = gr.Button("ابحث عن حديث", variant="primary", scale=2)
        clear_btn = gr.Button("مسح", variant="secondary", scale=1)

    gr.Markdown("**استفسارات مقترحة:**", rtl=True)
    with gr.Row(elem_classes="suggested-btn"):
        suggestion_buttons = [gr.Button(q, size="sm") for q in SUGGESTED_QUERIES[:4]]
    with gr.Row(elem_classes="suggested-btn"):
        suggestion_buttons += [gr.Button(q, size="sm") for q in SUGGESTED_QUERIES[4:]]

    gr.HTML(
        f"""
        <div id="threshold-note">
        يعرض النظام حديثاً واحداً حتى ثلاثة أحاديث، فقط إذا تجاوزت درجة صلتها
        بالاستفسار حدَّ العتبة المعتمد <b>{RELEVANCE_THRESHOLD}</b>.
        أي استفسار غير متعلق بحالة شعورية (كالطقس أو الرياضة) سترجع نتائجه
        دون هذا الحد، فلا يُعرض له أي حديث.
        </div>
        """
    )

    output = gr.Markdown(rtl=True, elem_id="results-box")

    submit_btn.click(fn=respond, inputs=query_box, outputs=output)
    query_box.submit(fn=respond, inputs=query_box, outputs=output)
    clear_btn.click(fn=lambda: ("", ""), inputs=None, outputs=[query_box, output])

    for btn in suggestion_buttons:
        btn.click(fn=use_suggestion, inputs=gr.State(btn.value), outputs=query_box).then(
            fn=respond, inputs=query_box, outputs=output
        )

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
