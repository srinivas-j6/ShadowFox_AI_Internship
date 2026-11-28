# 🎓 StudyMate AI — Student Utility Suite (ShadowFox AI Engineer Task 1)

A clean, sidebar-free AI student productivity web application built with **Python**, **Streamlit**, and the **Google Gemini API (`google-genai`)**.

---

## 🌟 Features

1. **📝 Note Summariser**: Converts raw lecture notes into a structured revision sheet (*Core Thesis*, *Key Concepts & Facts*, and *Key Vocabulary*).
2. **❓ Interactive Quiz**: Generates an interactive multiple-choice quiz using Gemini Structured JSON Outputs, complete with automatic grading and explanations.
3. **✍️ Answer Improver**: Evaluates rough student drafts and rewrites them to meet university exam standards.
4. **💡 Concept Explainer**: Explains difficult topics at *ELI5*, *High School*, or *Undergraduate* levels.
5. **📚 Study History Tab**: Built directly into the main tab bar so you can review and download all past outputs without any cluttered sidebar.

---

## 🚀 Setup & Running Locally

1. **Open the `.env` file** in the project folder and paste your Gemini API key:
   ```env
   GEMINI_API_KEY=AIzaSyYourActualKeyHere
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   python -m streamlit run app.py
   ```
