import streamlit as st
import pandas as pd
import pickle

# ── Load model ────────────────────────────────────────────────────────────────
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# ── Student data ──────────────────────────────────────────────────────────────
students = pd.DataFrame([
    {'id':'S23B13/002','name':'Alice Nakato',   'att':88,'cw':82,'ts':79,'sh':18,'pg':80,'course':'Computer Science'},
    {'id':'S23B13/099','name':'Brian Mugisha',  'att':45,'cw':38,'ts':42,'sh':4, 'pg':40,'course':'Information Technology'},
    {'id':'S23B13/078','name':'Carol Namukasa', 'att':91,'cw':88,'ts':85,'sh':22,'pg':87,'course':'Computer Science'},
    {'id':'S23B13/054','name':'David Okello',   'att':60,'cw':52,'ts':48,'sh':7, 'pg':55,'course':'Information Technology'},
    {'id':'S23B13/009','name':'Eve Atim',       'att':75,'cw':70,'ts':68,'sh':14,'pg':72,'course':'Computer Science'},
    {'id':'S23B13/037','name':'Frank Ssemanda', 'att':30,'cw':28,'ts':32,'sh':2, 'pg':35,'course':'Information Technology'},
    {'id':'S23B13/042','name':'Grace Akello',   'att':85,'cw':78,'ts':80,'sh':20,'pg':82,'course':'Information Technology'},
    {'id':'S23B13/028','name':'Henry Tumwine',  'att':55,'cw':48,'ts':50,'sh':8, 'pg':52,'course':'Computer Science'},
])

# ── Scoring helpers ───────────────────────────────────────────────────────────
def get_score(row):
    return round(
        row['att'] * 0.20 + row['cw'] * 0.25 + row['ts'] * 0.30 +
        min(row['sh'] / 35 * 100, 100) * 0.10 + row['pg'] * 0.15
    )

def get_risk(score):
    if score >= 70: return 'Low Risk', ''
    if score >= 50: return 'Medium Risk', ''
    return 'High Risk', ''

# ══════════════════════════════════════════════════════════════════════════════
# OFFLINE CHATBOT KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    {
        "keywords": ["test", "exam", "score", "mark", "grade", "low score", "poor grade", "fail exam"],
        "response": """Here are proven strategies to improve your test scores:

1. **Practice past papers** under timed conditions — this is the single most effective technique
2. **Study in focused 45-minute blocks** with 10-minute breaks (Pomodoro technique)
3. **Review every wrong answer** in practice tests — understanding why you got it wrong is more valuable than getting it right
4. **Form a study group** — explaining concepts to others strengthens your own understanding
5. **Start revision 3 weeks before** the exam, not the night before

Which subject are you struggling with most? I can give you more specific advice!"""
    },
    {
        "keywords": ["stress", "anxiety", "nervous", "worried", "pressure", "overwhelmed", "panic", "scared"],
        "response": """Exam stress is completely normal — here is how to manage it effectively:

1. **Break revision into small daily tasks** so nothing feels overwhelming
2. **Exercise for at least 20 minutes daily** — it genuinely reduces cortisol (the stress hormone)
3. **Sleep 7–8 hours** — memory consolidation happens during sleep, so all-nighters hurt more than help
4. **5-4-3-2-1 grounding technique** when panic hits: name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell, 1 you can taste
5. **Remember:** one exam does not define your entire future

You are doing better than you think. What specific part feels most stressful right now?"""
    },
    {
        "keywords": ["schedule", "plan", "timetable", "organise", "organize", "routine", "time management", "weekly"],
        "response": """Here is a recommended weekly study schedule:

| Day | Time | Activity |
|-----|------|----------|
| Monday | 6–8pm | Review today's lecture notes |
| Tuesday | 6–9pm | Deep study — hardest subject first |
| Wednesday | 6–8pm | Coursework and assignments |
| Thursday | 6–9pm | Deep study — second subject |
| Friday | 6–7:30pm | Light review and past papers |
| Saturday | 9am–1pm | Major 4-hour study block |
| Sunday | Rest | Light review only — rest is part of studying! |

**Golden rules:**
- Study your hardest subject when energy is highest
- Take a 10-minute break every 45 minutes
- Review new material within 24 hours of learning it

Would you like help adjusting this for your specific subjects?"""
    },
    {
        "keywords": ["attendance", "absent", "missing class", "skip class", "skip", "absent from"],
        "response": """Low attendance is one of the biggest risk factors for poor performance. Here is how to fix it:

1. **Identify the root cause** — is it motivation, transport, health, or something else? The solution depends on the cause
2. **Talk to your lecturer** honestly — they appreciate students who communicate rather than disappear
3. **Find a class buddy** who can share notes and keep you accountable
4. **Set a phone alarm** 30 minutes before each class
5. **Track your attendance** — seeing the number improves it

Target **80% attendance minimum**. Missing even one class per week adds up to a serious disadvantage across a semester.

What is making it difficult for you to attend?"""
    },
    {
        "keywords": ["coursework", "assignment", "failed", "fail", "submission", "deadline", "submit", "late"],
        "response": """Missing or failing coursework is stressful but always recoverable. Here is what to do:

**Immediate steps:**
1. **Talk to your lecturer today** — most give extensions if you ask *before* the deadline, not after
2. **Submit something** — a partial submission is always better than zero
3. **Break the task down:** outline → research → first draft → revise → submit

**Going forward:**
- Set calendar reminders for all deadlines at the start of every semester
- Use the university writing centre or peer study groups for feedback before submitting
- Start every assignment the day it is given, even if just 15 minutes of brainstorming

The most important step right now is to communicate with your lecturer — do not wait. Would you like tips on how to approach that conversation?"""
    },
    {
        "keywords": ["ai", "artificial intelligence", "machine learning", "neural network", "random forest", "decision tree", "algorithm", "deep learning", "overfitting"],
        "response": """Key AI topics to revise for your exams:

**Core concepts:**
- Supervised vs unsupervised vs reinforcement learning
- Decision trees and Random Forests *(what your performance predictor uses!)*
- Neural networks — layers, activation functions, backpropagation
- Overfitting and underfitting — the bias-variance tradeoff
- Training, validation, and test sets — why we split data
- Evaluation metrics: accuracy, precision, recall, F1-score

**For exams, make sure you can:**
- Explain how a decision tree makes decisions with a real example
- Describe why a Random Forest is better than a single decision tree
- Define precision vs recall and explain the difference clearly
- Draw and label a basic neural network

💡 **Pro tip:** This student predictor project is a perfect exam example — explain it as your real-world AI application! Would you like help understanding any specific AI concept?"""
    },
    {
        "keywords": ["networking", "network", "tcp", "ip", "protocol", "router", "switch", "dns", "http", "osi model", "subnet"],
        "response": """Essential networking topics for university level:

**OSI Model (7 layers — memorise this!):**
Physical → Data Link → Network → Transport → Session → Presentation → Application

Memory trick: **"Please Do Not Throw Sausage Pizza Away"**

**Must-know concepts:**
- TCP vs UDP — when and why each is used
- IP addressing — IPv4, IPv6, subnetting basics
- DNS — how domain names resolve to IP addresses
- HTTP vs HTTPS — the role of SSL/TLS encryption
- Routing protocols — RIP, OSPF, BGP at a basic level

**Exam favourite question:** Trace step-by-step what happens when you type a URL in your browser — practice this answer until it is automatic.

Which networking topic is giving you the most trouble?"""
    },
    {
        "keywords": ["database", "sql", "query", "mysql", "table", "join", "relational", "nosql", "normalise", "normalize", "normalisation"],
        "response": """Key database topics to master:

**SQL you must know:**
```sql
SELECT, WHERE, GROUP BY, ORDER BY, HAVING
INNER JOIN, LEFT JOIN, RIGHT JOIN
INSERT, UPDATE, DELETE
COUNT, SUM, AVG, MAX, MIN
```

**Design concepts:**
- Normalisation — 1NF, 2NF, 3NF (removing redundancy at each level)
- Primary keys, foreign keys, referential integrity
- Entity-Relationship (ER) diagrams
- ACID properties — Atomicity, Consistency, Isolation, Durability

**Best practice tip:** Write at least 10 SQL queries from scratch every revision session — databases are practical, and writing code beats reading it every time.

Would you like me to walk through normalisation steps or a specific SQL concept?"""
    },
    {
        "keywords": ["programming", "code", "python", "java", "bug", "error", "syntax", "debug", "function", "loop", "variable"],
        "response": """Programming improves fastest with deliberate daily practice:

**Study strategies:**
1. **Code every day** — even 20 minutes beats 2 hours of reading about code
2. **Read error messages carefully** before Googling — they usually point exactly to the problem
3. **Rubber duck debugging** — explain your code line by line out loud. You will often find the bug yourself
4. **Break problems into steps** before writing any code
5. **Read other people's code** — study open source projects on GitHub

**For Python specifically:**
- Master lists, dictionaries, and loops — they appear in almost every programme
- Understand functions, parameters, and return values clearly
- Practice file reading/writing and basic error handling (try/except)

What language are you working with and what specific concept is giving you trouble?"""
    },
    {
        "keywords": ["motivation", "give up", "drop out", "quit", "tired", "demotivated", "bored", "hard", "struggling", "cannot", "can't cope"],
        "response": """What you are feeling is completely valid — university is genuinely hard, and every student struggles at some point.

**Something important to remember:**
Struggling does not mean you are not capable. It means you are being challenged — and that is exactly where growth happens.

**When motivation drops:**
1. Take a genuine break — 30 minutes completely away from studying
2. Remind yourself of your original reason for being at university
3. Set one tiny goal for today only — something completable in 30 minutes
4. Talk to someone — a classmate, lecturer, or counsellor. Isolation makes it worse
5. Look at how far you have already come, not just how far you have left to go

This system predicts your performance so that help can happen early — that means your situation is always improvable. You are not out of options.

What specifically feels most overwhelming right now?"""
    },
    {
        "keywords": ["memory", "remember", "forget", "retention", "recall", "revision", "revise", "study technique"],
        "response": """The most effective study techniques (backed by research):

1. **Active recall** — close your notes and write down everything you remember. 3x more effective than re-reading
2. **Spaced repetition** — review after 1 day, then 3 days, then 1 week, then 2 weeks
3. **The Feynman technique** — explain any topic as if teaching a 12-year-old. Gaps in your explanation reveal gaps in your understanding
4. **Mind mapping** — connect concepts visually to see the big picture
5. **Past paper practice** — the closest simulation to the real exam

**Habits to stop immediately:**
- Highlighting without thinking
- Re-reading the same notes passively
- Cramming the night before
- Studying with phone notifications on

How many weeks until your next exam? I can help build a specific revision plan."""
    },
    {
        "keywords": ["improve", "better", "help me", "advice", "tips", "what should i do", "how to", "recommendation"],
        "response": """Here are the top evidence-based strategies for improving academic performance:

**The Big 5:**
1. **Spaced repetition** — review material at increasing intervals
2. **Active recall** — test yourself instead of re-reading notes
3. **Interleaving** — mix different subjects in one study session
4. **Teach it** — explain the concept as if teaching someone else
5. **Consistent small effort** — 1 hour every day beats 7 hours in one day

**Based on this system's performance weights:**
- Test scores carry the most weight (30%) — prioritise past paper practice
- Coursework is 25% — never miss a submission
- Attendance is 20% — every class missed is a double loss (content + marks)

Which of these strategies would you like to explore in more detail?"""
    },
    {
        "keywords": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "greetings"],
        "response": """Hello! Great to hear from you. I am your Academic Assistant, available 24/7 to help with your studies.

I can assist you with:
- 📊 Understanding your performance metrics
- 📚 Study strategies and revision techniques
- 📅 Creating personalised study schedules
- 🧠 Exam preparation and past paper tips
- 💆 Managing exam stress and staying motivated
- 💻 Subject help: AI, Networking, Databases, Programming

What would you like help with today?"""
    },
    {
        "keywords": ["thank", "thanks", "thank you", "helpful", "great", "good", "awesome", "excellent"],
        "response": """You are very welcome! That is what I am here for.

Remember — consistent effort every day is what separates good students from great ones. You have already taken a positive step by seeking help and understanding your performance.

Is there anything else I can help you with? Feel free to ask about any subject, study technique, or challenge you are facing."""
    },
]

DEFAULT_RESPONSE = """I don't have specific information on that exact topic, but here is some general guidance:

- For subject-specific questions, visit your lecturer during office hours
- Use the university library databases for in-depth research
- Study groups are very effective for difficult topics
- Break any difficult problem into smaller, manageable steps

**Topics I can help with:**
Study schedules • Exam stress • Test score improvement • Attendance
AI & Machine Learning • Networking • Databases • Python/Programming
Motivation & mindset • Memory techniques • Coursework help

What specific area would you like help with?"""


def get_bot_response(user_input: str, student_context: str = "") -> str:
    """Match user input to knowledge base and return best response."""
    user_lower = user_input.lower()

    # Check knowledge base for keyword matches
    for entry in KNOWLEDGE_BASE:
        if any(keyword in user_lower for keyword in entry["keywords"]):
            response = entry["response"]
            # Personalise if student context is available
            if student_context and any(k in user_lower for k in ["improve", "help", "advice", "better", "score"]):
                response += f"\n\n📊 **Your current data:** {student_context}"
            return response

    return DEFAULT_RESPONSE


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title='Student Performance System',
    layout='wide',
    page_icon='🎓'
)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📊 Lecturer Dashboard",
    "🎓 Student Predictor",
    "💬 AI Academic Assistant"
])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — LECTURER DASHBOARD
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.title('Lecturer Dashboard')
    st.caption('CMP 3101 — Artificial Intelligence')
    st.markdown('---')

    col_list, col_detail = st.columns([1, 2])

    with col_list:
        st.subheader('Students')
        search = st.text_input('Search', placeholder='Search by name...')
        filtered = students[students['name'].str.contains(search, case=False)] if search else students

        for _, s in filtered.iterrows():
            score = get_score(s)
            risk, icon = get_risk(score)
            label = f"{icon} {s['name']} ({s['id']})"
            if st.button(label, key=f"lec_{s['id']}", use_container_width=True):
                st.session_state['selected'] = s['id']

    with col_detail:
        if 'selected' not in st.session_state:
            st.info('👈 Click a student on the left to view their performance analysis.')
        else:
            s = students[students['id'] == st.session_state['selected']].iloc[0]
            score = get_score(s)
            risk, icon = get_risk(score)

            st.subheader(f"{s['name']} — {s['id']}")
            st.caption(s['course'])

            if risk == 'Low Risk':
                st.success(f"{icon} {risk} — Predicted Score: {score}%")
            elif risk == 'Medium Risk':
                st.warning(f"{icon} {risk} — Predicted Score: {score}%")
            else:
                st.error(f"{icon} {risk} — Predicted Score: {score}%")

            st.markdown('#### Performance Metrics')
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric('Attendance',  f"{s['att']}%")
            c2.metric('Coursework',  f"{s['cw']}%")
            c3.metric('Test Scores', f"{s['ts']}%")
            c4.metric('Study Hours', f"{s['sh']}h/wk")
            c5.metric('Past Grade',  f"{s['pg']}%")

            st.markdown('#### Recommendations')
            recs = []
            if s['att'] < 70: recs.append(f"📅 **Attendance is low ({s['att']}%)** — encourage attending all classes, target 80%+")
            if s['cw'] < 60:  recs.append(f"📝 **Coursework is weak ({s['cw']}%)** — set a submission check-in with the student")
            if s['ts'] < 60:  recs.append(f"📊 **Test scores are low ({s['ts']}%)** — recommend past paper practice and quizzes")
            if s['sh'] < 10:  recs.append(f"⏱ **Study hours are low ({s['sh']}h/wk)** — suggest a structured 15h/week study plan")

            if recs:
                for r in recs:
                    st.warning(r)
            else:
                st.success('✅ All metrics look healthy — student is on track!')

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — STUDENT PREDICTOR
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.title('Student Performance Predictor')
    st.caption('Enter your details to see your predicted performance')
    st.markdown('---')

    col1, col2 = st.columns(2)
    with col1:
        attendance     = st.slider('Attendance (%)', 0, 100, 75)
        coursework_avg = st.slider('Coursework average', 0, 100, 65)
        test_avg       = st.slider('Test score average', 0, 100, 60)
    with col2:
        study_hours = st.slider('Study hours per week', 0, 35, 10)
        past_grade  = st.slider('Past grade', 0, 100, 65)

    if st.button('Predict My Performance', use_container_width=True):
        input_data = pd.DataFrame(
            [[attendance, coursework_avg, test_avg, study_hours, past_grade]],
            columns=['attendance', 'coursework_avg', 'test_avg', 'study_hours', 'past_grade']
        )
        probability = model.predict_proba(input_data)[0][1]
        prob_pct    = round(probability * 100)

        if prob_pct >= 70:
            st.success(f"🟢 LOW RISK — Predicted pass probability: {prob_pct}%")
        elif prob_pct >= 50:
            st.warning(f"🟡 MEDIUM RISK — Predicted pass probability: {prob_pct}%")
        else:
            st.error(f"🔴 HIGH RISK — Predicted pass probability: {prob_pct}%")

        st.markdown('#### Recommendations')
        if attendance < 70:     st.warning("📅 Attendance is below 70% — aim for at least 80%.")
        if coursework_avg < 60: st.warning("📝 Complete all assignments — seek help early.")
        if test_avg < 60:       st.warning("📊 Practice past exam papers and timed quizzes.")
        if study_hours < 10:    st.warning("⏱ Increase study time to at least 15 hours per week.")
        if prob_pct >= 70:      st.success("✅ Keep up the great work — you are on track!")

        # Save context so the chatbot can personalise responses
        st.session_state['student_context'] = (
            f"Attendance: {attendance}%, Coursework: {coursework_avg}%, "
            f"Test scores: {test_avg}%, Study hours: {study_hours}h/wk, "
            f"Past grade: {past_grade}%, Predicted pass probability: {prob_pct}%"
        )
        st.info("💬 Go to the **AI Academic Assistant** tab for personalised study advice based on your results!")

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — AI ACADEMIC ASSISTANT (OFFLINE)
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.title('💬 AI Academic Assistant')
    st.caption('Answers student questions 24/7 — works completely offline, no internet required')
    st.markdown('---')

    # Initialise session state
    if 'chat_history' not in st.session_state:
        st.session_state['chat_history'] = []
    if 'student_context' not in st.session_state:
        st.session_state['student_context'] = ""

    # Show personalised context banner if predictor was used
    if st.session_state['student_context']:
        st.success(f"📊 **Personalised mode active** — your performance data is loaded: {st.session_state['student_context']}")

    # Quick question buttons
    st.markdown("**Quick questions — click to ask instantly:**")
    q_cols = st.columns(3)
    quick_qs = [
        ("📈 Improve test scores",     "How can I improve my test scores?"),
        ("📅 Study schedule",          "Can you create a weekly study schedule for me?"),
        ("💆 Manage exam stress",      "How do I manage exam stress and anxiety?"),
        ("🤖 Revise for AI exam",      "What topics should I revise for my AI exam?"),
        ("💻 Help with programming",   "How can I get better at programming?"),
        ("📡 Revise networking",       "What are the key networking topics to revise?"),
    ]
    for i, (label, question) in enumerate(quick_qs):
        if q_cols[i % 3].button(label, key=f"quick_{i}", use_container_width=True):
            st.session_state['chat_history'].append({'role': 'user', 'content': question})
            reply = get_bot_response(question, st.session_state['student_context'])
            st.session_state['chat_history'].append({'role': 'assistant', 'content': reply})
            st.rerun()

    st.markdown('---')

    # Welcome message if no history yet
    if not st.session_state['chat_history']:
        st.info("""👋 **Hello! I am your Academic Assistant.**

I can help you with study strategies, exam preparation, subject revision (AI, Networking, Databases, Programming), managing stress, and understanding your performance metrics.

Click a quick question above or type your own question below!""")

    # Display chat history
    for msg in st.session_state['chat_history']:
        if msg['role'] == 'user':
            with st.chat_message("user"):
                st.write(msg['content'])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg['content'])

    # Text input
    user_input = st.chat_input("Type your question here — I am here to help 24/7...")
    if user_input:
        st.session_state['chat_history'].append({'role': 'user', 'content': user_input})
        reply = get_bot_response(user_input, st.session_state['student_context'])
        st.session_state['chat_history'].append({'role': 'assistant', 'content': reply})
        st.rerun()

    # Clear chat
    if st.session_state['chat_history']:
        st.markdown('---')
        if st.button('🗑️ Clear conversation'):
            st.session_state['chat_history'] = []
            st.rerun()

    st.caption("🔒 Fully offline · No internet connection needed · Responses are for academic guidance only")
