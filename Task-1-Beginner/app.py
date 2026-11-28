import os
import json
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Load environment variables from .env file automatically
load_dotenv(override=True)

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & CLEAN CUSTOM STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="StudyMate AI | Student Utility Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Hide the sidebar completely */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        white-space: pre-wrap;
        background-color: #F3F4F6;
        border-radius: 6px 6px 0px 0px;
        padding: 10px 16px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #DBEAFE;
        color: #1E3A8A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. API KEY CONFIGURATION (FROM ENVIRONMENT / .ENV)
# ---------------------------------------------------------
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------
# 3. SESSION STATE INITIALIZATION
# ---------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

# ---------------------------------------------------------
# 4. SAMPLE DATA FOR ONE-CLICK TESTING
# ---------------------------------------------------------
SAMPLE_INPUTS = {
    "📝 Note Summariser": (
        "Photosynthesis is the biological process used by plants, algae, and certain bacteria "
        "to convert light energy into chemical energy. This chemical energy is stored in carbohydrate "
        "molecules, such as sugars and starches, which are synthesized from carbon dioxide and water. "
        "In most cases, oxygen is released as a waste product. Photosynthesis occurs in two main stages: "
        "light-dependent reactions and the Calvin cycle (light-independent reactions). In the light-dependent "
        "reactions, which take place in the thylakoid membrane of chloroplasts, chlorophyll absorbs sunlight "
        "and splits water molecules, producing ATP, NADPH, and oxygen. In the Calvin cycle, occurring in the "
        "stroma, ATP and NADPH are used to fix atmospheric carbon dioxide into glucose via the enzyme RuBisCO."
    ),
    "❓ Interactive Quiz": (
        "Supervised learning is a subcategory of machine learning and artificial intelligence. "
        "It is defined by its use of labeled datasets to train algorithms to classify data or predict "
        "outcomes accurately. As input data is fed into the model, it adjusts its weights until the model "
        "has been fitted appropriately, which occurs as part of the cross-validation process. Supervised "
        "learning helps organizations solve a variety of real-world problems at scale, such as classifying "
        "spam in a separate folder from your inbox. Two primary types of supervised learning problems are "
        "Classification (predicting discrete labels like spam vs. not spam using algorithms like Logistic "
        "Regression, Random Forests, or SVM) and Regression (predicting continuous numerical values like "
        "house prices using Linear Regression or Gradient Boosting)."
    ),
    "✍️ Answer Improver": (
        "Question: Explain why overfitting happens in machine learning.\n"
        "My Answer: Overfitting happens when a model learns the training data too well including the noise. "
        "Because of this it gets really high accuracy on training data but fails when given new test data "
        "because it memorized things instead of learning patterns."
    ),
    "💡 Concept Explainer": "How does Gradient Descent work in training neural networks?",
}

# ---------------------------------------------------------
# 5. VALIDATION & STRUCTURED PROMPT ENGINE
# ---------------------------------------------------------
# ---------------------------------------------------------
# 5. VALIDATION & STRUCTURED PROMPT ENGINE
# ---------------------------------------------------------
SYSTEM_INSTRUCTION = (
    "You are an expert academic tutor and educational content architect. "
    "Deliver strictly structured, accurate, exam-ready responses tailored to students. "
    "Never include conversational filler like 'Sure, here is your summary!'—begin directly "
    "with the requested academic sections."
)

def validate_request(tool_name: str, text: str, min_words: int = 10) -> tuple[bool, str]:
    """Performs strict validation before making an LLM API call."""
    if not API_KEY or API_KEY == "your_gemini_api_key_here":
        return (
            False,
            "Configuration Error: Valid GEMINI_API_KEY not found. Please add your API key inside the `.env` file "
            "or set it as an environment variable and restart the app.",
        )

    cleaned = text.strip()
    if not cleaned:
        return False, "Validation Error: Input area is empty. Please enter text or load a sample."

    if len(cleaned) > 15000:
        return False, f"Validation Error: Text exceeds 15,000 characters ({len(cleaned)} provided)."

    words = cleaned.split()
    if len(words) < min_words:
        return (
            False,
            f"Validation Error: '{tool_name}' requires at least {min_words} words for accurate results "
            f"(you entered {len(words)} words).",
        )
    return True, ""

def _execute_with_retry(api_call_fn, max_retries: int = 3):
    """Automatically retries transient 503 (High Demand) and 429 (Rate Limit) errors."""
    for attempt in range(max_retries):
        try:
            return api_call_fn()
        except APIError as e:
            if e.code in (429, 503) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Waits 1s, then 2s before retrying
                continue
            raise

def call_gemini_text(prompt: str, temp: float = 0.3) -> str:
    """Calls the Gemini API with error handling and automatic retry, returning clean text."""
    client = genai.Client(api_key=API_KEY)

    def _call():
        response = client.models.generate_content(
            model=DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temp,
            ),
        )
        if not response or not response.text:
            raise ValueError("The model returned an empty response. Please try again with clearer input.")
        return response.text

    return _execute_with_retry(_call)

def call_gemini_quiz_json(notes: str, num_q: int) -> list[dict]:
    """Uses Gemini Structured Outputs (JSON Schema) with automatic retry to generate an interactive quiz."""
    client = genai.Client(api_key=API_KEY)

    quiz_schema = {
        "type": "ARRAY",
        "description": "List of multiple choice questions based on the study notes.",
        "items": {
            "type": "OBJECT",
            "properties": {
                "question": {"type": "STRING", "description": "The quiz question text."},
                "options": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "Exactly 4 answer choices.",
                },
                "correct_index": {
                    "type": "INTEGER",
                    "description": "Zero-based index (0 to 3) of the correct option.",
                },
                "explanation": {
                    "type": "STRING",
                    "description": "Brief explanation of why the correct option is right.",
                },
            },
            "required": ["question", "options", "correct_index", "explanation"],
        },
    }

    prompt = (
        f"Create exactly {num_q} multiple-choice questions strictly based on the following study notes. "
        f"Each question must have exactly 4 distinct options.\n\n"
        f"Study Notes:\n\"\"\"{notes}\"\"\""
    )

    def _call():
        response = client.models.generate_content(
            model=DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="You are a strict academic examiner creating accurate multiple-choice questions.",
                response_mime_type="application/json",
                response_schema=quiz_schema,
                temperature=0.2,
            ),
        )
        if not response or not response.text:
            raise ValueError("Empty quiz response received from Gemini.")
        return json.loads(response.text)

    return _execute_with_retry(_call)

# ---------------------------------------------------------
# 6. HEADER & TABBED STUDENT WORKFLOWS (NO SIDEBAR)
# ---------------------------------------------------------
st.markdown('<div class="main-header">🎓 StudyMate AI — Student Utility Suite</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Structured AI workflows for note summarization, self-testing, '
    'exam answer refinement, concept mastery, and study history.</div>',
    unsafe_allow_html=True,
)

if not API_KEY:
    st.warning(
        "⚠️ **Setup Required:** `GEMINI_API_KEY` is currently empty. Open the `.env` file in your project folder, "
        "paste your Gemini API key (`GEMINI_API_KEY=AIza...`), save it, and refresh this page."
    )

history_count = len(st.session_state.history)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📝 Note Summariser",
    "❓ Interactive Quiz",
    "✍️ Answer Improver",
    "💡 Concept Explainer",
    f"📚 Study History ({history_count})",
])

# =========================================================
# TAB 1: NOTE SUMMARISER
# =========================================================
with tab1:
    st.subheader("Structured Note Summariser")
    st.write("Turn raw lecture notes or textbook paragraphs into a clean, exam-ready revision sheet.")

    col_opt, col_sample = st.columns([3, 1])
    with col_opt:
        summary_format = st.radio(
            "Output Style:",
            ["Exam Revision Sheet (Structured)", "Concise Bullet Points", "Flashcard Q&A Pairs"],
            horizontal=True,
        )
    with col_sample:
        if st.button("📋 Load Sample Notes", key="sample_sum", use_container_width=True):
            st.session_state["input_sum"] = SAMPLE_INPUTS["📝 Note Summariser"]

    notes_input = st.text_area(
        "Paste your study notes (minimum 15 words):",
        height=180,
        key="input_sum",
        placeholder="Paste lecture notes, textbook excerpts, or article text here...",
    )
    st.caption(f"Character count: {len(notes_input)} / 15,000 | Word count: {len(notes_input.split())}")

    if st.button("✨ Summarize Notes", type="primary", key="btn_sum"):
        valid, msg = validate_request("Note Summariser", notes_input, min_words=15)
        if not valid:
            st.error(msg)
        else:
            prompt = (
                f"Summarize the following study notes in the format: '{summary_format}'.\n"
                f"Include:\n"
                f"1. **Core Thesis / Overview** (2 sentences max)\n"
                f"2. **Key Concepts & Facts** (well-organized bullet points with bold keywords)\n"
                f"3. **Key Vocabulary / Definitions** (extracted from the text)\n\n"
                f"Notes:\n\"\"\"{notes_input.strip()}\"\"\""
            )
            with st.spinner("Structuring your revision sheet..."):
                try:
                    result = call_gemini_text(prompt, temp=0.3)
                    st.success("Revision sheet generated and saved to Study History!")
                    st.markdown("---")
                    st.markdown(result)
                    st.download_button(
                        "📥 Download Summary (.md)",
                        data=result,
                        file_name="revision_summary.md",
                        mime="text/markdown",
                    )
                    st.session_state.history.append({
                        "tool": "📝 Note Summariser",
                        "preview": notes_input.strip()[:50] + "...",
                        "output": result,
                    })
                except APIError as e:
                    st.error(f"Gemini API Error ({e.code}): {e.message}")
                except Exception as e:
                    st.error(f"Unexpected Error: {str(e)}")

# =========================================================
# TAB 2: INTERACTIVE QUIZ GENERATOR
# =========================================================
with tab2:
    st.subheader("Interactive Self-Assessment Quiz")
    st.write("Generate an interactive multiple-choice quiz directly from your study material and grade yourself.")

    col_q1, col_q2 = st.columns([3, 1])
    with col_q1:
        num_questions = st.slider("Number of Questions:", min_value=3, max_value=8, value=4)
    with col_q2:
        if st.button("📋 Load Sample Notes", key="sample_quiz", use_container_width=True):
            st.session_state["input_quiz"] = SAMPLE_INPUTS["❓ Interactive Quiz"]

    quiz_notes = st.text_area(
        "Paste notes to generate questions from (minimum 20 words):",
        height=160,
        key="input_quiz",
        placeholder="Paste the topic notes you want to be quizzed on...",
    )

    if st.button("🎯 Generate Interactive Quiz", type="primary", key="btn_quiz"):
        valid, msg = validate_request("Interactive Quiz", quiz_notes, min_words=20)
        if not valid:
            st.error(msg)
        else:
            with st.spinner("Building interactive quiz..."):
                try:
                    questions = call_gemini_quiz_json(quiz_notes.strip(), num_questions)
                    st.session_state.quiz_data = questions
                    st.session_state.quiz_submitted = False
                except APIError as e:
                    st.error(f"Gemini API Error ({e.code}): {e.message}")
                except Exception as e:
                    st.error(f"Failed to generate quiz: {str(e)}")

    if st.session_state.quiz_data:
        st.markdown("---")
        st.markdown("### 📝 Take Your Quiz")
        with st.form("interactive_quiz_form"):
            for idx, q in enumerate(st.session_state.quiz_data):
                st.markdown(f"**Q{idx + 1}. {q['question']}**")
                st.radio(
                    f"Select an option for Question {idx + 1}:",
                    options=q["options"],
                    index=None,
                    key=f"q_radio_{idx}",
                    label_visibility="collapsed",
                )
                st.write("")

            submitted = st.form_submit_button("✅ Submit & Grade Quiz", type="primary")
            if submitted:
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            total = len(st.session_state.quiz_data)
            summary_lines = []
            st.markdown("### 📊 Quiz Results & Explanations")
            for idx, q in enumerate(st.session_state.quiz_data):
                selected = st.session_state.get(f"q_radio_{idx}")
                correct_option = q["options"][q["correct_index"]]
                if selected == correct_option:
                    score += 1
                    st.success(f"**Q{idx + 1}: Correct!** ({correct_option})\n\n*Explanation:* {q['explanation']}")
                else:
                    st.error(
                        f"**Q{idx + 1}: Incorrect.** You selected: `{selected or 'No answer'}` | "
                        f"Correct Answer: **{correct_option}**\n\n*Explanation:* {q['explanation']}"
                    )
                summary_lines.append(f"**Q{idx + 1}. {q['question']}**\n- Correct Answer: {correct_option}\n- Explanation: {q['explanation']}")
            
            st.info(f"**Final Score: {score} / {total} ({round((score / total) * 100)}%)**")
            
            # Save completed quiz results to history if not already saved for this attempt
            quiz_record = f"**Score: {score}/{total}**\n\n" + "\n\n".join(summary_lines)
            if not st.session_state.history or st.session_state.history[-1]["output"] != quiz_record:
                st.session_state.history.append({
                    "tool": "❓ Quiz Attempt",
                    "preview": f"Score {score}/{total} — {quiz_notes.strip()[:35]}...",
                    "output": quiz_record,
                })

# =========================================================
# TAB 3: ANSWER IMPROVER
# =========================================================
with tab3:
    st.subheader("Exam & Assignment Answer Improver")
    st.write("Paste your rough draft answer to receive constructive feedback and an academically stronger rewrite.")

    col_a1, col_a2 = st.columns([3, 1])
    with col_a1:
        target_tone = st.selectbox(
            "Target Academic Standard:",
            ["University Exam Standard", "Concise & Direct (2-3 Marks)", "Detailed Essay / Long Answer"],
        )
    with col_a2:
        if st.button("📋 Load Sample Draft", key="sample_ans", use_container_width=True):
            st.session_state["input_ans"] = SAMPLE_INPUTS["✍️ Answer Improver"]

    draft_input = st.text_area(
        "Paste your question (optional) and draft answer (minimum 8 words):",
        height=180,
        key="input_ans",
        placeholder="Question: ...\nMy Draft Answer: ...",
    )

    if st.button("🚀 Improve My Answer", type="primary", key="btn_ans"):
        valid, msg = validate_request("Answer Improver", draft_input, min_words=8)
        if not valid:
            st.error(msg)
        else:
            prompt = (
                f"Evaluate and rewrite the following student draft answer to meet '{target_tone}'.\n"
                f"Structure your response into exactly three sections:\n"
                f"1. **Strengths & Gaps**: 2-3 bullet points analyzing what the student did well and what key terminology or logic was missing.\n"
                f"2. **Upgraded Exam-Ready Answer**: A polished, clear, high-scoring version of the answer.\n"
                f"3. **Key Vocabulary Added**: List 3-4 academic terms used in the improved answer.\n\n"
                f"Student Input:\n\"\"\"{draft_input.strip()}\"\"\""
            )
            with st.spinner("Evaluating and rewriting your draft..."):
                try:
                    result = call_gemini_text(prompt, temp=0.35)
                    st.success("Answer evaluation complete and saved to Study History!")
                    st.markdown("---")
                    st.markdown(result)
                    st.download_button(
                        "📥 Download Improved Answer (.md)",
                        data=result,
                        file_name="improved_answer.md",
                        mime="text/markdown",
                    )
                    st.session_state.history.append({
                        "tool": "✍️ Answer Improver",
                        "preview": draft_input.strip()[:50] + "...",
                        "output": result,
                    })
                except APIError as e:
                    st.error(f"Gemini API Error ({e.code}): {e.message}")
                except Exception as e:
                    st.error(f"Unexpected Error: {str(e)}")

# =========================================================
# TAB 4: CONCEPT EXPLAINER
# =========================================================
with tab4:
    st.subheader("Multi-Level Concept Explainer")
    st.write("Break down complex theories, formulas, or algorithms at your preferred depth.")

    col_c1, col_c2 = st.columns([3, 1])
    with col_c1:
        depth_level = st.radio(
            "Comprehension Level:",
            ["ELI5 (Intuitive & Simple)", "High School / Introductory", "Undergraduate / Technical"],
            horizontal=True,
        )
    with col_c2:
        if st.button("📋 Load Sample Topic", key="sample_con", use_container_width=True):
            st.session_state["input_con"] = SAMPLE_INPUTS["💡 Concept Explainer"]

    concept_input = st.text_area(
        "Enter the concept or question you want explained (minimum 2 words):",
        height=130,
        key="input_con",
        placeholder="e.g., Explain Bayes' Theorem with an example, or How does TCP three-way handshake work?",
    )

    if st.button("💡 Explain Concept", type="primary", key="btn_con"):
        valid, msg = validate_request("Concept Explainer", concept_input, min_words=2)
        if not valid:
            st.error(msg)
        else:
            prompt = (
                f"Explain the following concept tailored to a '{depth_level}' level.\n"
                f"Use this exact structure:\n"
                f"1. **Core Definition**: Clear, jargon-free explanation.\n"
                f"2. **Real-World Analogy**: An intuitive everyday comparison.\n"
                f"3. **How It Works (Step-by-Step)**: Logical breakdown of the mechanism or formula.\n"
                f"4. **Common Exam Pitfall**: One frequent mistake or misconception students should avoid.\n\n"
                f"Concept/Question:\n\"\"\"{concept_input.strip()}\"\"\""
            )
            with st.spinner("Crafting structured explanation..."):
                try:
                    result = call_gemini_text(prompt, temp=0.4)
                    st.success("Explanation ready and saved to Study History!")
                    st.markdown("---")
                    st.markdown(result)
                    st.download_button(
                        "📥 Download Explanation (.md)",
                        data=result,
                        file_name="concept_explanation.md",
                        mime="text/markdown",
                    )
                    st.session_state.history.append({
                        "tool": "💡 Concept Explainer",
                        "preview": concept_input.strip()[:50] + "...",
                        "output": result,
                    })
                except APIError as e:
                    st.error(f"Gemini API Error ({e.code}): {e.message}")
                except Exception as e:
                    st.error(f"Unexpected Error: {str(e)}")

# =========================================================
# TAB 5: STUDY HISTORY
# =========================================================
with tab5:
    st.subheader("📚 Session Study History")
    st.write("Review, copy, or download everything you have generated in this study session.")

    if not st.session_state.history:
        st.info("Your study history is currently empty. Generate a summary, quiz, improved answer, or explanation in the other tabs to see it saved here!")
    else:
        col_h1, col_h2 = st.columns([4, 1])
        with col_h1:
            st.caption(f"Total saved items: {len(st.session_state.history)}")
        with col_h2:
            if st.button("🗑️ Clear All History", use_container_width=True):
                st.session_state.history = []
                st.rerun()

        st.divider()
        for idx, item in enumerate(reversed(st.session_state.history)):
            item_num = len(st.session_state.history) - idx
            with st.expander(f"#{item_num} | {item['tool']} — {item['preview']}", expanded=(idx == 0)):
                st.markdown(item["output"])
                st.download_button(
                    label="📥 Download Item (.md)",
                    data=item["output"],
                    file_name=f"studymate_history_{item_num}.md",
                    mime="text/markdown",
                    key=f"dl_hist_{idx}",
                )
