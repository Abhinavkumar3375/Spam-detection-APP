"""
Spam Detection System — Pure Python Edition
============================================
No numpy · No sklearn · No scipy · No DLL issues

Dependencies: Flask only
Run:
    python -m pip install flask
    python app.py
Then open http://127.0.0.1:5000
"""

import re
import string
import math
from collections import defaultdict
from flask import Flask, request, jsonify, render_template_string

STOPWORDS = {
    "i","me","my","we","our","you","your","he","she","it","they","them",
    "what","which","who","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","do","does","did",
    "will","would","could","should","may","might","a","an","the","and",
    "but","or","so","for","of","in","on","at","to","by","with","about",
    "as","from","up","out","if","then","than","just","more","also","not",
}

TRAINING_DATA = [
    ("Congratulations you've won a gift card click here to claim now", "spam"),
    ("FREE entry in weekly competition to win FA Cup Final tickets", "spam"),
    ("URGENT your account has been compromised verify immediately", "spam"),
    ("You have been selected for a cash prize reply with your bank details", "spam"),
    ("Lose 30 pounds in 30 days buy our miracle weight loss pills now", "spam"),
    ("Get cheap Viagra and Cialis online no prescription needed", "spam"),
    ("WINNER as a valued customer you have been selected to receive a prize", "spam"),
    ("Claim your free iPhone limited time offer act now", "spam"),
    ("Make 5000 per week working from home no experience needed", "spam"),
    ("Your PayPal account is limited click here to restore access now", "spam"),
    ("Investment opportunity double your money in 7 days guaranteed", "spam"),
    ("You owe taxes pay immediately or face arrest call this number now", "spam"),
    ("Hot singles in your area are waiting for you click to meet them", "spam"),
    ("Buy followers likes and views boost your social media instantly", "spam"),
    ("Exclusive deal 90 percent off luxury watches today only", "spam"),
    ("Nigerian prince needs your help transferring 10 million you get 30 percent", "spam"),
    ("Earn money fast join our MLM program and retire in 6 months", "spam"),
    ("Your computer has a virus call our toll free number immediately", "spam"),
    ("Debt consolidation erase all your debt legally overnight", "spam"),
    ("Amazing weight loss secret doctors don't want you to know", "spam"),
    ("You have a pending package pay to release it now", "spam"),
    ("Lowest mortgage rates ever refinance today no credit check", "spam"),
    ("Casino online play and win real money sign up bonus", "spam"),
    ("WARNING your subscription expires today renew or lose access", "spam"),
    ("Free gift waiting claim before midnight or lose it forever", "spam"),
    ("Click now to claim your reward before it expires today", "spam"),
    ("Congratulations you are our lucky winner claim prize immediately", "spam"),
    ("Urgent response required your bank account will be suspended", "spam"),
    ("Special offer only for you buy now and save big money", "spam"),
    ("Win a luxury vacation free entry no purchase necessary click here", "spam"),
    ("Hey are we still on for lunch tomorrow at noon", "ham"),
    ("Please find attached the quarterly report for your review", "ham"),
    ("Can you pick up milk and eggs on your way home", "ham"),
    ("The meeting has been rescheduled to 3 PM on Friday", "ham"),
    ("Happy birthday hope you have a wonderful day", "ham"),
    ("I finished the project let me know if you need any changes", "ham"),
    ("Thank you for your application we will be in touch shortly", "ham"),
    ("Your Amazon order has been shipped and will arrive by Thursday", "ham"),
    ("Don't forget your doctor's appointment tomorrow at 10 AM", "ham"),
    ("Great work on the presentation the client was very impressed", "ham"),
    ("I'll be late to the office today please start without me", "ham"),
    ("Your bank statement for October is now available online", "ham"),
    ("Can we reschedule our call to next week I have a conflict", "ham"),
    ("The team is going for drinks after work want to join", "ham"),
    ("Please review the attached document and send your feedback", "ham"),
    ("Flight confirmation your booking for December is confirmed", "ham"),
    ("Just checking in how are you feeling after the surgery", "ham"),
    ("The software update is ready please restart your computer", "ham"),
    ("Your invoice is due at the end of the month", "ham"),
    ("Let's catch up over coffee this weekend if you're free", "ham"),
    ("I've shared the document with you please add your comments", "ham"),
    ("Reminder team standup at 9 AM tomorrow see you all then", "ham"),
    ("The package arrived in perfect condition thank you", "ham"),
    ("Hi just wanted to confirm receipt of your payment", "ham"),
    ("Looking forward to seeing you at the conference next month", "ham"),
    ("Can you send me the report when you get a chance", "ham"),
    ("I will be out of office next week back on Monday", "ham"),
    ("Thanks for the quick reply really appreciate your help", "ham"),
    ("The project deadline has been moved to next Friday", "ham"),
    ("Please let me know if you have any questions or concerns", "ham"),
]

def preprocess(text: str) -> list:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "url", text)
    text = re.sub(r"\d+", "num", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

class NaiveBayesClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_counts = defaultdict(int)
        self.word_counts  = defaultdict(lambda: defaultdict(int))
        self.vocab = set()
        self.classes = []

    def fit(self, X, y):
        self.classes = list(set(y))
        for tokens, label in zip(X, y):
            self.class_counts[label] += 1
            for token in tokens:
                self.word_counts[label][token] += 1
                self.vocab.add(token)
        return self

    def _log_prob(self, tokens, label):
        log_p = math.log(self.class_counts[label] / sum(self.class_counts.values()))
        vocab_size = len(self.vocab)
        word_total = sum(self.word_counts[label].values())
        for token in tokens:
            count = self.word_counts[label].get(token, 0)
            log_p += math.log((count + self.alpha) / (word_total + self.alpha * vocab_size))
        return log_p

    def predict(self, tokens):
        scores = {cls: self._log_prob(tokens, cls) for cls in self.classes}
        return max(scores, key=scores.get)

    def predict_proba(self, tokens):
        scores = {cls: self._log_prob(tokens, cls) for cls in self.classes}
        max_s  = max(scores.values())
        exp_s  = {cls: math.exp(s - max_s) for cls, s in scores.items()}
        total  = sum(exp_s.values())
        return {cls: v / total for cls, v in exp_s.items()}

print("Training model...")
X_train = [preprocess(t) for t, _ in TRAINING_DATA]
y_train = [l for _, l in TRAINING_DATA]
model = NaiveBayesClassifier(alpha=1.0).fit(X_train, y_train)
correct = sum(model.predict(x) == y for x, y in zip(X_train, y_train))
print(f"Ready — Training accuracy: {correct}/{len(y_train)} ({correct/len(y_train):.0%})")

SPAM_SIGNALS = {
    "free","win","winner","prize","cash","urgent","claim","offer","click",
    "guaranteed","credit","congratulations","selected","reward","limited",
    "expire","verify","account","bank","password","deal","money","buy","now",
    "exclusive","bonus","gift","lucky","earn","fast",
}

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SpamShield</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#0a0a0f;--surface:#12121a;--card:#1a1a26;--border:#2a2a3d;--accent:#ff3c5f;--safe:#00e5a0;--text:#e8e8f0;--muted:#6b6b8a;--fh:'Syne',sans-serif;--fm:'DM Mono',monospace}
body{background:var(--bg);color:var(--text);font-family:var(--fm);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:48px 20px 80px}
.container{max-width:720px;width:100%}
.header{text-align:center;margin-bottom:48px}
.badge{display:inline-block;font-size:11px;letter-spacing:3px;text-transform:uppercase;color:var(--accent);border:1px solid var(--accent);padding:4px 14px;border-radius:2px;margin-bottom:20px}
h1{font-family:var(--fh);font-size:clamp(40px,8vw,72px);font-weight:800;line-height:1;letter-spacing:-2px}
h1 span{color:var(--accent)}
.subtitle{color:var(--muted);font-size:13px;margin-top:12px;letter-spacing:1px}
.card{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:32px;margin-bottom:24px}
.lbl{font-size:11px;text-transform:uppercase;letter-spacing:2px;color:var(--muted);margin-bottom:10px;display:block}
textarea{width:100%;height:150px;background:var(--surface);border:1px solid var(--border);border-radius:3px;color:var(--text);font-family:var(--fm);font-size:14px;padding:16px;resize:vertical;outline:none;transition:border-color .2s}
textarea:focus{border-color:var(--accent)}
textarea::placeholder{color:var(--muted)}
.actions{display:flex;gap:12px;margin-top:16px}
button{flex:1;padding:14px;background:var(--accent);color:#fff;border:none;border-radius:3px;font-family:var(--fh);font-weight:700;font-size:15px;letter-spacing:1px;text-transform:uppercase;cursor:pointer;transition:opacity .15s}
button:hover{opacity:.85}
button:disabled{opacity:.4;cursor:not-allowed}
.clr{flex:0 0 auto;padding:14px 20px;background:var(--surface);border:1px solid var(--border);color:var(--muted);font-size:13px}
.result-card{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:28px 32px;display:none;animation:si .3s ease}
@keyframes si{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.verdict{font-family:var(--fh);font-size:36px;font-weight:800;letter-spacing:-1px;display:flex;align-items:center;gap:14px;margin-bottom:20px}
.verdict.spam{color:var(--accent)}.verdict.ham{color:var(--safe)}
.conf-bar-wrap{height:6px;background:var(--border);border-radius:3px;overflow:hidden}
.conf-bar{height:100%;border-radius:3px;transition:width .6s cubic-bezier(.4,0,.2,1)}
.conf-bar.spam{background:var(--accent)}.conf-bar.ham{background:var(--safe)}
.conf-pct{font-size:22px;font-weight:500;margin-top:6px}
.tokens{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.token{padding:4px 10px;border-radius:2px;font-size:12px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.hs{border-color:var(--accent);color:var(--accent)}.hh{border-color:var(--safe);color:var(--safe)}
.examples{margin-top:28px}
.et{font-size:11px;text-transform:uppercase;letter-spacing:2px;color:var(--muted);margin-bottom:14px}
.eg{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media(max-width:520px){.eg{grid-template-columns:1fr}}
.ep{background:var(--surface);border:1px solid var(--border);border-radius:3px;padding:12px 14px;font-size:12px;color:var(--muted);cursor:pointer;transition:border-color .15s,color .15s;text-align:left}
.ep:hover{border-color:var(--accent);color:var(--text)}
.ep .tag{font-size:10px;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px;display:block}
.ep.se .tag{color:var(--accent)}.ep.he .tag{color:var(--safe)}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="badge">Pure Python · Naive Bayes · No DLLs</div>
    <h1>Spam<span>Shield</span></h1>
    <p class="subtitle">Paste any message · Get an instant verdict</p>
  </div>
  <div class="card">
    <span class="lbl">Message Input</span>
    <textarea id="msg" placeholder="Paste or type your message here…"></textarea>
    <div class="actions">
      <button id="btn" onclick="analyze()">Analyze Message</button>
      <button class="clr" onclick="clearAll()">Clear</button>
    </div>
  </div>
  <div class="result-card" id="result">
    <div class="verdict" id="verdict"><span id="icon"></span><span id="vt"></span></div>
    <div class="lbl">Confidence</div>
    <div class="conf-bar-wrap"><div class="conf-bar" id="bar"></div></div>
    <div class="conf-pct" id="pct"></div>
    <div class="lbl" style="margin-top:18px">Key Signals</div>
    <div class="tokens" id="tokens"></div>
  </div>
  <div class="examples">
    <div class="et">Try an example</div>
    <div class="eg" id="grid"></div>
  </div>
</div>
<script>
const EX=[
  {l:"spam",t:"Congratulations! You've won a free gift card. Click now to claim your prize!"},
  {l:"spam",t:"URGENT: Your account will be suspended. Verify your bank details immediately."},
  {l:"ham", t:"Hey, the meeting is moved to 3 PM on Friday. See you then!"},
  {l:"ham", t:"Your order has been shipped and will arrive by Thursday. Thanks!"},
];
const g=document.getElementById("grid");
EX.forEach(e=>{
  const b=document.createElement("button");
  b.className=`ep ${e.l==="spam"?"se":"he"}`;
  b.innerHTML=`<span class="tag">${e.l}</span>${e.t}`;
  b.onclick=()=>{document.getElementById("msg").value=e.t;analyze();};
  g.appendChild(b);
});
async function analyze(){
  const msg=document.getElementById("msg").value.trim();
  if(!msg)return;
  document.getElementById("result").style.display="none";
  document.getElementById("btn").disabled=true;
  try{
    const r=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:msg})});
    const d=await r.json();
    if(d.error){alert(d.error);return;}
    const s=d.label==="spam";
    const p=(d.confidence*100).toFixed(1);
    const v=document.getElementById("verdict");
    v.className=`verdict ${d.label}`;
    document.getElementById("icon").textContent=s?"🚫":"✅";
    document.getElementById("vt").textContent=s?"SPAM":"NOT SPAM";
    const b=document.getElementById("bar");
    b.className=`conf-bar ${d.label}`;b.style.width=p+"%";
    document.getElementById("pct").textContent=p+"% confident";
    const tb=document.getElementById("tokens");tb.innerHTML="";
    d.tokens.forEach(t=>{const sp=document.createElement("span");sp.className=`token ${s?"hs":"hh"}`;sp.textContent=t;tb.appendChild(sp);});
    document.getElementById("result").style.display="block";
  }finally{document.getElementById("btn").disabled=false;}
}
function clearAll(){document.getElementById("msg").value="";document.getElementById("result").style.display="none";}
document.getElementById("msg").addEventListener("keydown",e=>{if(e.key==="Enter"&&e.ctrlKey)analyze();});
</script>
</body>
</html>"""

app = Flask(__name__)

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field."}), 400
    raw = data["text"].strip()
    if not raw:
        return jsonify({"error": "Empty message."}), 400
    tokens = preprocess(raw)
    label  = model.predict(tokens)
    proba  = model.predict_proba(tokens)
    conf   = proba[label]
    if label == "spam":
        highlights = [t for t in tokens if t in SPAM_SIGNALS][:8] or tokens[:6]
    else:
        highlights = [t for t in tokens if len(t) > 3][:6]
    return jsonify({"label": label, "confidence": round(conf, 4),
                    "tokens": highlights,
                    "probabilities": {k: round(v,4) for k,v in proba.items()}})

if __name__ == "__main__":
    print("\nSpamShield running at http://127.0.0.1:5000\n")
    app.run(debug=True)
