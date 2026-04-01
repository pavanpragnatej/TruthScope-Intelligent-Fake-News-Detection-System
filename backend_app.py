from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import re
import string
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# ─── SYNTHETIC TRAINING DATA ────────────────────────────────────────────────

REAL_NEWS = [
    "Scientists discover new treatment for Alzheimer's disease that shows promising results in clinical trials.",
    "NASA confirms water ice found in permanently shadowed craters on the Moon's south pole.",
    "Federal Reserve raises interest rates by 0.25% to combat ongoing inflation concerns.",
    "WHO reports global measles cases have increased by 30% due to declining vaccination rates.",
    "Study published in Nature shows correlation between sleep deprivation and increased cancer risk.",
    "United Nations Security Council passes resolution condemning recent ceasefire violations.",
    "Tesla reports quarterly earnings exceeding analyst expectations with record vehicle deliveries.",
    "Climate scientists warn Arctic permafrost thawing faster than previously modeled, releasing methane.",
    "New archaeological discovery in Egypt reveals previously unknown pharaonic burial complex.",
    "Supreme Court rules 5-4 in landmark case on digital privacy rights and government surveillance.",
    "European Central Bank announces new quantitative easing measures to stimulate economic growth.",
    "Breakthrough in quantum computing enables error correction at room temperature, say researchers.",
    "WHO warns of increasing antibiotic resistance threatening the efficacy of modern medicine.",
    "Astronomers detect gravitational waves from the most massive black hole merger ever recorded.",
    "Global food prices reach decade high due to supply chain disruptions and extreme weather events.",
    "Oxford University study links ultra-processed food consumption to accelerated brain aging.",
    "International Monetary Fund upgrades global growth forecast amid easing inflation pressures.",
    "Cybersecurity researchers uncover sophisticated state-sponsored malware targeting critical infrastructure.",
    "Vaccine efficacy data shows updated COVID boosters provide strong protection against new variants.",
    "Census data reveals significant demographic shifts in urban population distribution across major cities.",
    "Renewable energy capacity surpasses fossil fuels for the first time in global electricity generation.",
    "Federal authorities arrest suspects in multi-billion dollar cryptocurrency fraud scheme.",
    "Scientists identify genetic markers associated with exceptional longevity in centenarian populations.",
    "Trade negotiations between major economies collapse amid disputes over agricultural subsidies.",
    "New satellite data reveals accelerating ice sheet loss in both polar regions beyond model predictions.",
    "Healthcare workers in 12 countries walk off the job demanding better pay and working conditions.",
    "Tech giants face antitrust scrutiny as regulators investigate potential market manipulation practices.",
    "Researchers develop biodegradable plastic alternative from seaweed with comparable industrial strength.",
    "Historical drought conditions threaten crop yields across multiple continents this growing season.",
    "Global aviation body mandates new safety protocols following series of near-miss incidents.",
    "Peer-reviewed study confirms link between air pollution exposure and cognitive decline in elderly.",
    "Central bank governor signals potential shift in monetary policy amid cooling labor market data.",
    "International Space Station crew successfully repairs critical life support system during spacewalk.",
    "New data from longitudinal study reveals exercise significantly reduces dementia risk over decades.",
    "Currency markets react sharply to unexpected central bank policy announcement this morning.",
    "Scientists publish first complete human genome sequence, marking milestone in medical research.",
    "Regional elections produce surprising results as incumbent parties lose ground to new movements.",
    "Marine biologists document largest coral bleaching event ever recorded across Pacific reef systems.",
    "Major pharmaceutical company recalls blood pressure medication due to contamination concerns.",
    "Economists warn of recession risk as consumer confidence drops to multi-year low in latest survey.",
]

FAKE_NEWS = [
    "BREAKING: Secret government documents prove the moon landing was filmed in a Hollywood studio!",
    "SHOCKING: Scientists admit 5G towers are actually mind control devices installed by globalists!",
    "EXPOSED: Big Pharma hiding miracle cancer cure that eliminates all tumors in 3 days!",
    "BOMBSHELL: Ancient aliens built the pyramids, new 'suppressed' evidence reveals the truth!",
    "ALERT: Drinking bleach mixed with lemon juice cures coronavirus instantly doctors don't want you to know!",
    "CONSPIRACY CONFIRMED: Bill Gates microchips hidden in COVID vaccines tracked by satellites!",
    "UNBELIEVABLE: Flat Earth finally proven by whistleblower NASA engineer risking his life!",
    "SMOKING GUN: Democrats caught running child trafficking ring from pizza restaurant basement!",
    "MIRACLE CURE: Man cures stage 4 cancer eating raw garlic and baking soda doctors furious!",
    "LEAKED: Obama born in Kenya secret documents finally released proving citizenship fraud!",
    "BANNED: This one weird trick cures diabetes permanently Big Pharma doesn't want you to know!",
    "EXPOSED: Chemtrails contain toxic chemicals that cause autism and mind control!",
    "SHOCKING TRUTH: The Earth is actually hollow and populated by advanced underground civilization!",
    "ALERT: Fluoride in water supply is actually rat poison used to dumb down the population!",
    "CONFIRMED: Reptilian shapeshifters control world governments and banking systems globally!",
    "BREAKING: Soros pays antifa millions to start civil war and destroy America from within!",
    "BOMBSHELL: Secret Illuminati document reveals plan to reduce world population by 90 percent!",
    "SCANDAL: George Soros controls all mainstream media and feeds us fake propaganda daily!",
    "MIRACLE: Woman grows new kidney using apple cider vinegar and turmeric doctors shocked!",
    "EXPOSED: COVID-19 never existed it was all fake to install global communist government!",
    "BANNED VIDEO: The truth about vaccines causing autism that YouTube is desperately trying to censor!",
    "SHOCKING: Obama secretly a Muslim working to impose Sharia law across the United States!",
    "ALERT: Mainstream media caught fabricating entire stories to push globalist New World Order!",
    "EXCLUSIVE: Area 51 worker confesses aliens living among us directing American foreign policy!",
    "BOMBSHELL: Climate change completely fabricated by scientists to steal research grant money!",
    "BREAKING: Doctors admitting hospitals secretly euthanizing patients for government population control!",
    "EXPOSED: Princess Diana murdered by British royal family to silence her explosive revelations!",
    "ALERT: Secret globalist plan to replace white Europeans with migrants exposed by whistleblower!",
    "SHOCKING TRUTH: The 2020 election was stolen by switching millions of votes via algorithm!",
    "MIRACLE CURE: Drinking your own urine daily cures cancer arthritis and all chronic diseases!",
    "BOMBSHELL: Mainstream scientists hiding proof that evolution is completely fabricated theory!",
    "EXCLUSIVE: George W Bush personally planned 9/11 attacks building 7 proves inside job!",
    "ALERT: WHO planning mandatory vaccine implants that track your every movement worldwide!",
    "SHOCKING: Secret documents prove the Holocaust numbers were completely exaggerated for sympathy!",
    "EXPOSED: All major world leaders are actually clones controlled by shadow puppet masters!",
    "BREAKING: Fake nurse crisis actors caught rehearsing hospital scenes for CNN fake news segment!",
    "BOMBSHELL: Scientists suppressing discovery that sun causes zero global warming whatsoever!",
    "ALERT: Tap water contains estrogen compounds deliberately added to feminize male population!",
    "SHOCKING TRUTH: Electricity companies hide free energy technology invented by Nikola Tesla in 1901!",
    "EXCLUSIVE: CDC whistleblower exposes massive autism vaccine link they desperately buried in 1998!",
]

# ─── MODEL TRAINING ──────────────────────────────────────────────────────────

def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def build_models():
    texts = REAL_NEWS + FAKE_NEWS
    labels = [0] * len(REAL_NEWS) + [1] * len(FAKE_NEWS)  # 0=real, 1=fake

    processed = [preprocess(t) for t in texts]
    X_train, X_test, y_train, y_test = train_test_split(
        processed, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        stop_words='english',
        min_df=1
    )

    models = {
        "Logistic Regression": Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True, stop_words='english', min_df=1)), ('clf', LogisticRegression(max_iter=1000, C=1.0))]),
        "Passive Aggressive": Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True, stop_words='english', min_df=1)), ('clf', PassiveAggressiveClassifier(max_iter=1000))]),
        "LinearSVC":          Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True, stop_words='english', min_df=1)), ('clf', LinearSVC(max_iter=2000))]),
        "Random Forest":      Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=3000, sublinear_tf=True, stop_words='english', min_df=1)), ('clf', RandomForestClassifier(n_estimators=100, random_state=42))]),
        "Gradient Boosting":  Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=3000, sublinear_tf=True, stop_words='english', min_df=1)), ('clf', GradientBoostingClassifier(n_estimators=100, random_state=42))]),
    }

    trained = {}
    metrics = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc  = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec  = recall_score(y_test, preds, zero_division=0)
        f1   = f1_score(y_test, preds, zero_division=0)

        trained[name] = pipeline
        metrics[name] = {
            "accuracy":  round(acc  * 100, 2),
            "precision": round(prec * 100, 2),
            "recall":    round(rec  * 100, 2),
            "f1_score":  round(f1   * 100, 2),
        }

    return trained, metrics

print("Training models…")
MODELS, MODEL_METRICS = build_models()
print("Models ready.")

# ─── FEATURE ANALYSIS ────────────────────────────────────────────────────────

SENSATIONAL_WORDS = [
    'breaking','shocking','bombshell','exposed','alert','exclusive','confirmed',
    'miracle','banned','leaked','secret','conspiracy','whistleblower','truth',
    'globalist','illuminati','deep state','chemtrail','microchip','reptilian',
    'don\'t want you to know','they don\'t want','wake up','sheeple','plandemic'
]

CREDIBILITY_PATTERNS = [
    r'\b(study|research|according to|scientists|researchers|published|journal)\b',
    r'\b(university|institute|department|agency|organization)\b',
    r'\b(percent|statistics|data|evidence|report)\b',
]

def analyze_text(text):
    lower = text.lower()

    # Sensationalism score
    sens_hits = [w for w in SENSATIONAL_WORDS if w in lower]
    sens_score = min(len(sens_hits) / 5, 1.0)

    # Credibility signals
    cred_hits = sum(1 for p in CREDIBILITY_PATTERNS if re.search(p, lower))
    cred_score = min(cred_hits / len(CREDIBILITY_PATTERNS), 1.0)

    # Caps ratio
    caps = sum(1 for c in text if c.isupper())
    caps_ratio = caps / max(len(text), 1)

    # Exclamation marks
    excl = text.count('!')
    excl_score = min(excl / 3, 1.0)

    # Word count
    words = text.split()

    return {
        "word_count": len(words),
        "sensationalism_score": round(sens_score * 100),
        "credibility_score": round(cred_score * 100),
        "caps_ratio": round(caps_ratio * 100, 1),
        "exclamation_count": excl,
        "sensational_words": sens_hits[:6],
    }

# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text or len(text) < 20:
        return jsonify({"error": "Please provide at least 20 characters of text."}), 400

    processed = preprocess(text)
    results = {}
    for name, model in MODELS.items():
        t0 = time.time()
        pred = model.predict([processed])[0]
        try:
            prob = model.predict_proba([processed])[0]
            confidence = round(max(prob) * 100, 1)
        except:
            confidence = None
        elapsed = round((time.time() - t0) * 1000, 2)
        results[name] = {
            "prediction": "FAKE" if pred == 1 else "REAL",
            "confidence": confidence,
            "inference_ms": elapsed,
        }

    # Ensemble vote
    votes = [1 if r["prediction"] == "FAKE" else 0 for r in results.values()]
    ensemble_pred = "FAKE" if sum(votes) > len(votes) / 2 else "REAL"
    avg_conf = round(np.mean([r["confidence"] for r in results.values() if r["confidence"] is not None]), 1)

    features = analyze_text(text)

    return jsonify({
        "ensemble": {"prediction": ensemble_pred, "confidence": avg_conf, "votes": sum(votes), "total": len(votes)},
        "models": results,
        "features": features,
    })

@app.route('/api/metrics', methods=['GET'])
def metrics():
    return jsonify(MODEL_METRICS)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "models": list(MODELS.keys())})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
